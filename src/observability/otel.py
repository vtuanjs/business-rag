"""OpenTelemetry-backed observability seam — the in-app replacement for
`ai_tutor.langfuse_utils` (ADR 0008, `docs/tracing-in-admin.md`).

Instrumentation speaks the vendor-neutral OTel API; the default (and today
only) exporter is `PostgresSpanProcessor`, which writes finished spans into
`trace_spans` via the `storages.TraceStore` Protocol (plus a `cost_usd`
`trace_scores` row derived from any `MODEL_ATTEMPT` span's `cost_usd`
attribute — `ai_gateway.tracing.OtelTracer` emits that attribute but cannot
call `score_current_trace` itself without importing this package).
`score_current_trace` writes every other score directly into `trace_scores`
— same split as `TraceStore.add_spans`/`add_scores`.

Same keyless-is-free contract `langfuse_utils` held: nothing is configured
unless `OTEL_TRACING_ENABLED` is truthy, so the test suite and local dev run
fully offline. Every public function is best-effort — a tracing failure must
never break the call it's observing.

`observe`/`score_current_trace`/`update_current_span`/
`update_current_observation`/`trace_callbacks` mirror `langfuse_utils`'
function shapes so call sites (`tutor_flow.py`, `tools/router.py`,
`api/service.py`, `evals/runner.py`) change only their import line once
they're repointed (P4).
"""

import asyncio
import functools
import inspect
import logging
import os
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Literal, ParamSpec, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace import SpanProcessor as _SpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

from ai_gateway.tracing import _COST_SCORE as COST_SCORE
from ai_gateway.tracing import _EMBEDDING_FAILED_SCORE as EMBEDDING_FAILED_SCORE
from ai_gateway.tracing import SPAN_KIND_ATTR
from pkg.utils import naive_utcnow, redact_pii, uuid7
from storages.interface import SessionStore, TraceStore
from storages.postgres.models import (
    ScoreType,
    SpanKind,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
)

logger = logging.getLogger(__name__)

_ENV_FLAG = "OTEL_TRACING_ENABLED"
_SAMPLE_RATE_ENV = "TRACE_SAMPLE_RATE"
_OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
_TRACER_NAME = "ai_tutor"
_SESSION_ATTR = "ai_tutor.session_id"
_RESERVED_ATTRS = {_SESSION_ATTR, SPAN_KIND_ATTR}

TraceStoreFactory = Callable[[], AbstractAsyncContextManager[TraceStore]]
SessionStoreFactory = Callable[[], AbstractAsyncContextManager[SessionStore]]

_current_session_id: ContextVar[str | None] = ContextVar("_current_session_id", default=None)
_provider: TracerProvider | None = None
_trace_store_factory: TraceStoreFactory | None = None
_session_store_factory: SessionStoreFactory | None = None

P = ParamSpec("P")
T = TypeVar("T")


def _enabled() -> bool:
    return bool(os.environ.get(_ENV_FLAG))


def tracing_enabled() -> bool:
    """Public keyless-is-free check for callers that would otherwise do
    non-trivial work (e.g. an extra DB lookup) purely to build trace
    metadata — skip that work entirely rather than build it and have
    `update_current_span`/`update_current_observation` silently drop it."""
    return _enabled()


def _sample_rate() -> float:
    """Fraction of sessions to capture, in `[0.0, 1.0]`. Unset or unparsable
    defaults to `1.0` (capture everything) — same fail-open stance as every
    other best-effort function in this module."""
    raw = os.environ.get(_SAMPLE_RATE_ENV)
    if raw is None:
        return 1.0
    try:
        rate = float(raw)
    except ValueError:
        return 1.0
    return min(max(rate, 0.0), 1.0)


def _should_sample() -> bool:
    return random.random() < _sample_rate()


def configure(
    *,
    trace_store_factory: TraceStoreFactory | None = None,
    session_store_factory: SessionStoreFactory | None = None,
) -> None:
    """(Re)configure the OTel provider. Called lazily on first use with the
    real `storages.providers.get_trace_store`/`get_session_store` factories;
    tests call this directly with factories bound to the in-memory SQLite
    fixture so no module stays wired to a real Postgres connection between
    test runs.

    Also registers the provider as OTel's *global* one
    (`trace.set_tracer_provider`) — `ai_gateway.tracing.OtelTracer` (a
    standalone package that must not import this one, see
    `.claude/rules/architecture.md`) has no other way to reach this
    provider; its default constructor arg is exactly
    `opentelemetry.trace.get_tracer(...)`, the global-lookup API, per that
    class's own docstring ("forwards to whatever TracerProvider is
    registered globally"). Without this call every `model_attempt`/
    `cache_hit` span `OtelTracer` emits binds to the ambient no-op provider
    and is silently dropped — never reaching `PostgresSpanProcessor`, so
    `/admin` traces never show a model call, only the `FLOW_METHOD`/`TOOL`
    spans created directly through this module's own `_tracer()`. OTel's
    global registration is set-once-per-process (a second call just logs a
    warning and is ignored) — fine for the real lazy-once-per-app-lifetime
    call this function is designed for; `tests/test_otel_tracing.py`'s
    `_reset_otel_state` fixture resets the OTel-internal globals too, so
    each test still gets its own registered provider."""
    global _provider, _trace_store_factory, _session_store_factory

    if trace_store_factory is None:
        from storages.providers import get_trace_store

        trace_store_factory = get_trace_store
    if session_store_factory is None:
        from storages.providers import get_session_store

        session_store_factory = get_session_store
    _trace_store_factory = trace_store_factory
    _session_store_factory = session_store_factory

    provider = TracerProvider(resource=Resource.create({"service.name": _TRACER_NAME}))
    provider.add_span_processor(PostgresSpanProcessor(trace_store_factory))
    _add_otlp_span_processor(provider)
    _provider = provider
    trace.set_tracer_provider(provider)


def _add_otlp_span_processor(provider: TracerProvider) -> None:
    """Additionally export every span to an OTLP collector (e.g. Jaeger,
    `local/docker-compose.yml`'s `jaeger` service) when
    `OTEL_EXPORTER_OTLP_ENDPOINT` is set — purely additive to
    `PostgresSpanProcessor`, which stays the source of truth for `/admin`'s
    session/span browsing, `cost_usd` scoring, and the ADR 0010 archiver;
    this gives an operator a standard trace-visualization UI (Jaeger's
    waterfall/search) alongside that, with zero change to what `/admin`
    reads. No-op — same keyless-is-free contract as `_ENV_FLAG` above — if
    unset, so tests and local dev never try to reach a collector."""
    endpoint = os.environ.get(_OTLP_ENDPOINT_ENV)
    if not endpoint:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))


def _ensure_configured() -> TracerProvider | None:
    if not _enabled():
        return None
    if _provider is None:
        configure()
    return _provider


def _tracer() -> trace.Tracer | None:
    provider = _ensure_configured()
    if provider is None:
        return None
    return provider.get_tracer(_TRACER_NAME)


def _run_best_effort(coro: Awaitable[None]) -> None:
    async def _safe() -> None:
        try:
            await coro
        except Exception:  # noqa: BLE001 — a write failure must never break the caller
            logger.debug("otel write failed", exc_info=True)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            asyncio.run(_safe())
        except Exception:  # noqa: BLE001 — same best-effort contract, no running loop case
            logger.debug("otel write failed", exc_info=True)
        return
    loop.create_task(_safe())


class PostgresSpanProcessor(_SpanProcessor):
    """Writes each finished span into `trace_spans` via `TraceStore`, plus a
    derived `cost_usd` `TraceScore` for `MODEL_ATTEMPT` spans (the exporter
    equivalent of what `LangfuseCostTracer` used to score directly —
    `ai_gateway.tracing.OtelTracer` cannot call `score_current_trace` itself
    without importing this package). A span attributes to whichever session id
    is live: either stamped on it directly (`observe()`-created spans) or,
    for spans `ai_gateway`'s `OtelTracer` creates with no knowledge of this
    module, read from `_current_session_id` at `on_end` time — safe because
    `on_end` fires synchronously in the same coroutine/task context that
    `span.end()` was called from, and Python's `contextvars` propagate
    through nested `await`s within one task. A span with no session either
    way (nothing opened one in this call's context) is dropped rather than
    written with a null FK — `TraceSpan.session_id` is required, and until
    `api.service` opens a root session per request (P4.2), no
    caller sets it."""

    def __init__(self, trace_store_factory: TraceStoreFactory):
        self._trace_store_factory = trace_store_factory

    def on_start(self, span: Span, parent_context: object | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        attrs = dict(span.attributes or {})
        session_id = attrs.get(_SESSION_ATTR) or _current_session_id.get()
        if not session_id:
            return
        row = _span_to_row(span, session_id, attrs)
        # A span is one kind or the other, never both, so the first match wins.
        score = _cost_score(row, attrs) or _embedding_failed_score(row, attrs)
        _run_best_effort(self._write(row, score))

    async def _write(self, row: TraceSpan, score: TraceScore | None) -> None:
        async with self._trace_store_factory() as store:
            await store.add_spans([row])
            if score is not None:
                await store.add_scores([score])

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _cost_score(row: TraceSpan, attrs: dict) -> TraceScore | None:
    if row.kind != SpanKind.MODEL_ATTEMPT:
        return None
    cost = attrs.get("cost_usd")
    if cost is None:
        return None
    return TraceScore(
        id=uuid7(),
        session_id=row.session_id,
        span_id=row.id,
        name=COST_SCORE,
        data_type=ScoreType.NUMERIC,
        value_num=float(cost),
        comment=row.model_id,
    )


def _embedding_failed_score(row: TraceSpan, attrs: dict) -> TraceScore | None:
    """Turn an `EMBEDDING_FAILURE` span (emitted by `ai_gateway.embeddings`)
    into a score, the same exporter-side derivation `_cost_score` does — and for
    the same reason: `ai_gateway` can't call `score_current_trace` itself.

    Worth scoring rather than leaving as just a span: `embed_text` swallows the
    error and its callers degrade to an empty retrieval channel, so without a
    score a broken embedder is indistinguishable from a query that legitimately
    matched nothing. CATEGORICAL on the model id so a dashboard can slice by
    which model is failing."""
    if row.kind != SpanKind.EMBEDDING_FAILURE:
        return None
    return TraceScore(
        id=uuid7(),
        session_id=row.session_id,
        span_id=row.id,
        name=EMBEDDING_FAILED_SCORE,
        data_type=ScoreType.CATEGORICAL,
        value_str=row.model_id,
        # The emitter reports the cause as an attribute (already PII-redacted),
        # not as span status — `_span_to_row` only fills `row.error` from status.
        comment=attrs.get("error"),
    )


def _span_to_row(span: ReadableSpan, session_id: str, attrs: dict) -> TraceSpan:
    error = None
    if span.status.status_code == StatusCode.ERROR and span.status.description:
        error = redact_pii(span.status.description)[0]

    duration_ms = None
    if span.start_time and span.end_time:
        duration_ms = (span.end_time - span.start_time) / 1_000_000

    started_at = (
        datetime.fromtimestamp(span.start_time / 1e9, tz=UTC).replace(tzinfo=None)
        if span.start_time
        else None
    )

    kind_value = attrs.get(SPAN_KIND_ATTR, SpanKind.FLOW_METHOD.value)
    try:
        kind = SpanKind(kind_value)
    except ValueError:
        kind = SpanKind.FLOW_METHOD

    span_id = f"{span.context.span_id:016x}" if span.context else uuid7()

    return TraceSpan(
        id=span_id,
        session_id=session_id,
        parent_id=f"{span.parent.span_id:016x}" if span.parent else None,
        name=span.name,
        kind=kind,
        model_id=attrs.get("model_id"),
        provider=attrs.get("provider"),
        outcome=attrs.get("outcome"),
        input_tokens=attrs.get("input_tokens"),
        output_tokens=attrs.get("output_tokens"),
        cost_usd=attrs.get("cost_usd"),
        ttft_ms=attrs.get("ttft_ms"),
        duration_ms=duration_ms,
        error=error,
        attributes={k: v for k, v in attrs.items() if k not in _RESERVED_ATTRS},
        **({"started_at": started_at} if started_at else {}),
    )


def set_current_session(session_id: str | None) -> object:
    """Bind `session_id` onto the current context so spans started within it
    (and `score_current_trace` calls) attribute to that session. Returns the
    `contextvars.Token` for `reset_current_session`. Used by
    `api.service` to open a root session per graph invocation (P4.2)
    and directly by tests."""
    return _current_session_id.set(session_id)


def reset_current_session(token: object) -> None:
    _current_session_id.reset(token)  # type: ignore[arg-type]


@asynccontextmanager
async def open_session(
    kind: TraceSessionKind,
    *,
    user_id: int | None = None,
    thread_id: str | None = None,
    request_id: str | None = None,
    eval_run_id: str | None = None,
) -> AsyncIterator[str | None]:
    """Open a root `trace_sessions` row for one logical interaction (a
    chat/hint/solution graph invocation — `api.service`; or one eval case run
    — `evals.runner._score_case`, `kind=EVAL`, `user_id=None`,
    `eval_run_id` set when the case ran as part of an admin-triggered
    `EvalRun`) and bind it as the current session for the `async with` block,
    so every span/
    score produced inside — by `observe()`, by `ai_gateway`'s `OtelTracer`,
    by `score_current_trace` — attributes to it. Yields `None` (a no-op)
    when tracing isn't configured or opening/closing the session fails —
    best-effort, same as every other function here: a tracing outage must
    never block the request it's wrapping. Roll-up aggregates
    (`total_cost_usd`/`total_tokens`/`span_count`) are left `None`/`0` on
    close deliberately, not just left over from an earlier cut: spans/scores
    are written by fire-and-forget background tasks that may still be in
    flight when the session closes, so a `finish()`-time count is never
    reliable. `/admin` doesn't read these columns — `GET /admin/sessions*`
    computes the same aggregates live from `trace_spans`
    (`TraceStore.aggregate_for_sessions`, a `SUM`/`COUNT ... GROUP BY
    session_id` query) at read time instead, once every write has long since
    landed.

    Sampled per-session, not per-span: `TRACE_SAMPLE_RATE` (`[0.0, 1.0]`,
    default `1.0`) is drawn once here, before the session row exists. An
    unsampled call yields `None` — the same no-op path as tracing being
    disabled entirely — so no `trace_sessions` row is created and no span/
    score produced inside the block attributes anywhere (nothing sets
    `_current_session_id`, and `PostgresSpanProcessor.on_end` drops any span
    with no session bound). Deciding once here, rather than per-span via an
    OTel `Sampler`, matters because spans in this app attribute to a session
    through `_current_session_id` — a contextvar — not through OTel's
    trace/parent mechanism, so a `Sampler` keyed on `trace_id` could sample
    some spans of a session in and others out, leaving a session with gaps.
    This way a session is always all-or-nothing."""
    if not _enabled():
        yield None
        return
    _ensure_configured()
    factory = _session_store_factory
    if factory is None:
        yield None
        return
    if not _should_sample():
        yield None
        return

    session_id: str | None = None
    try:
        async with factory() as store:
            row = await store.create(
                TraceSession(
                    kind=kind,
                    user_id=user_id,
                    thread_id=thread_id,
                    request_id=request_id,
                    eval_run_id=eval_run_id,
                )
            )
            session_id = row.id
    except Exception:  # noqa: BLE001 — opening a session must never break the request
        logger.debug("otel open_session failed", exc_info=True)
        yield None
        return

    token = set_current_session(session_id)
    try:
        yield session_id
    finally:
        reset_current_session(token)
        try:
            async with factory() as store:
                await store.finish(
                    session_id,
                    ended_at=naive_utcnow(),
                    total_cost_usd=None,
                    total_tokens=None,
                    span_count=0,
                )
        except Exception:  # noqa: BLE001 — closing a session must never break the request
            logger.debug("otel open_session finish failed", exc_info=True)


def observe(
    name: str | None = None, *, kind: SpanKind = SpanKind.FLOW_METHOD
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator wrapping a sync or async function in an OTel span, same
    role as Langfuse's `@observe`. A no-op wrapper (still calls the
    function) when tracing isn't configured."""

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        span_name = name or func.__qualname__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
                tracer = _tracer()
                if tracer is None:
                    return await func(*args, **kwargs)
                with tracer.start_as_current_span(span_name) as span:
                    _stamp_session(span, kind)
                    try:
                        return await func(*args, **kwargs)
                    except Exception as exc:
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            tracer = _tracer()
            if tracer is None:
                return func(*args, **kwargs)
            with tracer.start_as_current_span(span_name) as span:
                _stamp_session(span, kind)
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    span.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise

        return sync_wrapper

    return decorator


def _stamp_session(span: Span, kind: SpanKind) -> None:
    session_id = _current_session_id.get()
    if session_id:
        span.set_attribute(_SESSION_ATTR, session_id)
    span.set_attribute(SPAN_KIND_ATTR, kind.value)


def score_current_trace(
    *,
    name: str,
    value: float | str,
    data_type: Literal["NUMERIC", "CATEGORICAL", "BOOLEAN", "TEXT"] | None = None,
    comment: str | None = None,
) -> None:
    """Attach a score to the session currently in scope
    (`set_current_session`). Same keyless gate + best-effort contract as
    `langfuse_utils.score_current_trace` — a no-op when tracing isn't
    configured or no session is open, and a write failure never raises into
    the traced call."""
    if not _enabled():
        return
    session_id = _current_session_id.get()
    if not session_id:
        return
    _ensure_configured()
    factory = _trace_store_factory
    if factory is None:
        return

    resolved_type = (
        ScoreType(data_type)
        if data_type in ("NUMERIC", "CATEGORICAL", "BOOLEAN")
        else (ScoreType.NUMERIC if isinstance(value, (int, float)) else ScoreType.CATEGORICAL)
    )
    span = trace.get_current_span()
    span_id = (
        f"{span.get_span_context().span_id:016x}" if span.get_span_context().is_valid else None
    )
    row = TraceScore(
        id=uuid7(),
        session_id=session_id,
        span_id=span_id,
        name=name,
        data_type=resolved_type,
        value_num=float(value) if resolved_type == ScoreType.NUMERIC else None,
        value_str=str(value) if resolved_type != ScoreType.NUMERIC else None,
        comment=comment,
    )

    async def _write() -> None:
        async with factory() as store:
            await store.add_scores([row])

    _run_best_effort(_write())


def update_current_observation(
    *, input: object | None = None, output: object | None = None
) -> None:
    """Stamp the span currently in scope with human-readable input/output,
    same role as `langfuse_utils.update_current_observation`. A no-op when
    tracing isn't configured. Both are PII-redacted — same stance
    `_span_to_row` already holds for `error` — since these land verbatim in
    `trace_spans.attributes` (student questions/answers can carry emails,
    phone numbers, etc.)."""
    if not _enabled():
        return
    span = trace.get_current_span()
    if not span.get_span_context().is_valid:
        return
    if input is not None:
        span.set_attribute("input", redact_pii(str(input))[0])
    if output is not None:
        span.set_attribute("output", redact_pii(str(output))[0])


def update_current_span(*, name: str | None = None, metadata: dict | None = None) -> None:
    """Rename/annotate the span currently in scope, same role as
    `langfuse_utils.update_current_span`. A no-op when tracing isn't
    configured."""
    if not _enabled():
        return
    span = trace.get_current_span()
    if not span.get_span_context().is_valid:
        return
    if name:
        span.update_name(name)
    for key, val in (metadata or {}).items():
        span.set_attribute(f"metadata.{key}", str(val))


def trace_callbacks() -> list:
    """LangChain callback list for OTel tracing, same call-site role as
    `langfuse_utils.langfuse_callbacks` (`config={"callbacks": ...}` on a
    graph/chain invocation). Deliberately always `[]`: Langfuse's callback
    handler earned its keep by auto-instrumenting every LangChain
    run (LLM/chain/tool) with no manual placement — but here, the two kinds
    of run that matter are already covered by explicit spans:
    `ai_gateway.tracing.OtelTracer` emits a `model_attempt` span per
    provider call (from `CallEvent`, independent of LangChain's callback
    system), and every flow method / tool execution that should be a span
    already carries an `observe()` decorator. A generic callback-to-span
    adapter would mostly duplicate that coverage for the cost of tracking
    LangChain's run-id/parent-run-id tree — not worth it per ADR 0008's
    "not rebuilding Langfuse" trade-off. Kept as a function (not deleted)
    so call sites keep the same `config={"callbacks": trace_callbacks()}`
    shape as before, and so a real handler can land here later without
    another call-site change."""
    return []
