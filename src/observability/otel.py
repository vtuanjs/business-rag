"""OpenTelemetry-backed observability seam (ADR 0008, refocused by ADR 0021).

Instrumentation speaks the vendor-neutral OTel API. There are two sinks, and
the split between them is the whole design:

- **This app's Postgres** gets only what has to be *complete*:
  `UsageSpanProcessor` distils each `MODEL_ATTEMPT` span into an `llm_usage`
  row (tokens/cost/latency, the source for `/admin/stats`, `daily_stats` and
  drift's cost/latency signals) plus a derived `cost_usd` score, and each
  `EMBEDDING_FAILURE` span into an `embedding_failed` score.
  `score_current_trace` writes every other score directly into
  `trace_scores`. Never sampled — a 10% sample of spend is not a number
  anyone can act on, and drift compares a 7-day window to a 21-day baseline.
- **Jaeger** (any OTLP collector) gets the full span waterfall, sampled at
  `OTEL_SAMPLE_RATE` (default 10%). Span trees are a debugging tool, and
  this keeps them out of the request path and out of this database — see
  `UsageSpanProcessor`'s docstring for what that cost before.

Session correlation is Hatchet's (`HatchetInstrumentor`): work runs as a
task, so `hatchet.start_step_run` is the trace root and `workflow_run_id`
the id that resolves in both Jaeger and the Hatchet dashboard. `open_session`
therefore no longer hand-rolls a parent tree — it records the `TraceSession`
row the scores/usage hang off, adopting Hatchet's run id when there is one
and falling back to a generated id for the entry points that aren't tasks
(`just eval`, `just ingest`).

Same keyless-is-free contract as ever: nothing is configured unless
`OTEL_TRACING_ENABLED` is truthy, so the test suite and local dev run fully
offline. Every public function is best-effort — a tracing failure must never
break the call it's observing.
"""

import asyncio
import functools
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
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
from observability.settings import get_observability_settings
from pkg.utils import naive_utcnow, redact_pii, uuid7
from storages.interface import SessionStore, TraceStore
from storages.postgres.models import (
    LlmUsage,
    ScoreType,
    SpanKind,
    TraceScore,
    TraceSession,
    TraceSessionKind,
)

logger = logging.getLogger(__name__)

# Env-var names the OTel config maps to — the values are read through
# `ObservabilitySettings` (observability/settings.py), not `os.environ`; these
# name the same vars so tests can set/clear them and readers see the mapping.
_ENV_FLAG = "OTEL_TRACING_ENABLED"
_SAMPLE_RATE_ENV = "OTEL_SAMPLE_RATE"
_OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
# Stamped onto every span inside a step-run by HatchetInstrumentor.
_HATCHET_RUN_ID_ATTR = "hatchet.workflow_run_id"
# The OTLP/HTTP signal path the collector (Jaeger's receiver) listens on. Per
# the OTel spec, `OTEL_EXPORTER_OTLP_ENDPOINT` is a *base* URL to which this is
# appended; the HTTP exporter, when handed an explicit `endpoint=`, uses it
# verbatim instead — so a bare `http://host:4318` would POST to `/` and 404,
# and BatchSpanProcessor swallows that silently (no spans, no error). We
# normalize the base URL to spare that trap. (Protocol constant, not config.)
_OTLP_TRACES_PATH = "/v1/traces"
# Instrumentation-scope tracer name — an internal span-source identifier,
# distinct from the exported resource's `service.name` (that's config, read
# from `ObservabilitySettings.otel_service_name`).
_TRACER_NAME = "business-rag"
_SESSION_ATTR = "business-rag.session_id"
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
    return get_observability_settings().otel_tracing_enabled


def tracing_enabled() -> bool:
    """Public keyless-is-free check for callers that would otherwise do
    non-trivial work (e.g. an extra DB lookup) purely to build trace
    metadata — skip that work entirely rather than build it and have
    `update_current_span`/`update_current_observation` silently drop it."""
    return _enabled()


def _otel_sample_rate() -> float:
    """Fraction of *traces* to export to Jaeger, in `[0.0, 1.0]` — read from
    `ObservabilitySettings.otel_sample_rate`, which clamps/fails-open on a
    typo'd env.

    Applies to the OTLP export only. `llm_usage`/`trace_scores` are written
    for every session regardless: this knob trades away debugging detail,
    never billing or quality data (ADR 0021)."""
    return get_observability_settings().otel_sample_rate


def _instrument_hatchet(provider: TracerProvider) -> None:
    """Hand trace scaffolding to Hatchet (ADR 0021) — its instrumentor makes
    the task span the trace root and stamps `hatchet.*` onto child spans, so a
    turn's `@observe` spans and `model_attempt` nest under the task
    automatically instead of this module hand-rolling a parent tree.

    Delegated to `orchestrator.instrument_otel` (the SDK call itself lives
    there, so `hatchet_sdk` stays imported by `orchestrator` alone — the same
    rule `ai_gateway` holds for provider SDKs). This is the one place
    `observability` reaches into the orchestrator, the mirror of
    `ai_gateway.gateway` importing `storages` for its cache."""
    from orchestrator import instrument_otel

    instrument_otel(provider)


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

    # Provider sampler is ALWAYS_ON (the default) on purpose: the sampler
    # decides whether a span is *recorded at all*, and a non-recording span
    # never fires `on_end` — so sampling here would silently drop that
    # fraction of `llm_usage`/`trace_scores` too, exactly the billing/quality
    # data ADR 0021 says must be complete. Sampling is instead applied only to
    # the OTLP/Jaeger export (`_add_otlp_span_processor`), so every span still
    # reaches `UsageSpanProcessor` while only a fraction ships to Jaeger.
    service_name = get_observability_settings().otel_service_name
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(UsageSpanProcessor(trace_store_factory))
    _add_otlp_span_processor(provider)
    _provider = provider
    trace.set_tracer_provider(provider)
    _instrument_hatchet(provider)


def _add_otlp_span_processor(provider: TracerProvider) -> None:
    """Export spans to an OTLP collector (Jaeger, `local/docker-compose.yml`'s
    `jaeger` service) when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Since ADR
    0021 this is the *only* place a full span waterfall exists — `/admin` no
    longer has one to read. No-op — same keyless-is-free contract as
    `_ENV_FLAG` above — if unset, so tests and local dev never try to reach a
    collector; the `llm_usage`/`trace_scores` writes are unaffected either
    way."""
    endpoint = get_observability_settings().otel_exporter_otlp_endpoint
    if not endpoint:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider.add_span_processor(
        _TraceSampledProcessor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=_normalize_otlp_endpoint(endpoint))),
            rate=_otel_sample_rate(),
        )
    )


def _normalize_otlp_endpoint(endpoint: str) -> str:
    """Append the `/v1/traces` signal path to a base OTLP/HTTP URL so the
    intuitive `OTEL_EXPORTER_OTLP_ENDPOINT=http://host:4318` works, while
    leaving a value that already targets the path (or any other explicit path)
    untouched — see `_OTLP_TRACES_PATH`."""
    trimmed = endpoint.rstrip("/")
    if trimmed.endswith(_OTLP_TRACES_PATH):
        return trimmed
    from urllib.parse import urlsplit

    # Only the bare base form (host[:port], no path) gets the path appended; a
    # caller who set some other explicit path meant it, so pass that through.
    return trimmed + _OTLP_TRACES_PATH if not urlsplit(trimmed).path else endpoint


# 2^64 — `trace_id`'s low 64 bits, the space the ratio decision is drawn from
# (mirrors OTel's own `TraceIdRatioBased`). A trace exports iff those bits
# fall under `rate * 2^64`.
_TRACE_ID_SPACE = 1 << 64


class _TraceSampledProcessor(_SpanProcessor):
    """Forwards a fraction of *traces* to the wrapped exporter, decided
    deterministically from `trace_id` so a whole trace is exported or dropped
    together — never half a waterfall in Jaeger (ADR 0021).

    This sits at the export edge rather than on the provider's sampler on
    purpose: the sampler gates whether a span is recorded at all, which would
    also drop `llm_usage`/`trace_scores`. Here every span is still recorded
    and handed to `UsageSpanProcessor`; only the copy bound for Jaeger is
    thinned. The trace-id-hash decision matches what a provider-level
    `TraceIdRatioBased` would have chosen, so a Hatchet task and its whole
    subtree (sharing one trace_id via context propagation) agree."""

    def __init__(self, inner: _SpanProcessor, *, rate: float) -> None:
        self._inner = inner
        self._bound = int(rate * _TRACE_ID_SPACE)

    def _keep(self, span: ReadableSpan) -> bool:
        ctx = span.context
        if ctx is None:
            return False
        return (ctx.trace_id & (_TRACE_ID_SPACE - 1)) < self._bound

    def on_start(self, span: Span, parent_context: object | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        if self._keep(span):
            self._inner.on_end(span)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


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


# Fire-and-forget span/score writes scheduled per running loop. `on_end`
# (a sync SDK callback) can't be awaited, so its writes are detached tasks —
# fine under a long-lived server loop, but a Hatchet task's loop stops
# advancing pending work the moment the task coroutine returns, orphaning them
# (ADR 0020). `drain_pending_writes()` lets the `open_session` boundary await
# them before the task ends. Keyed by loop id so a drain only waits on its own
# loop's writes, never another's.
_pending_writes: dict[int, set[asyncio.Task]] = {}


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
    task = loop.create_task(_safe())
    pending = _pending_writes.setdefault(id(loop), set())
    pending.add(task)
    task.add_done_callback(pending.discard)


async def drain_pending_writes() -> None:
    """Await the fire-and-forget span/score writes scheduled on the current
    loop, so they land before a caller (a Hatchet task) returns and its loop
    stops draining them. Best-effort — never raises."""
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        return
    tasks = _pending_writes.get(loop_id)
    if tasks:
        await asyncio.gather(*list(tasks), return_exceptions=True)


class UsageSpanProcessor(_SpanProcessor):
    """Distils each finished span into the two things this database still
    keeps (ADR 0021): an `llm_usage` row per `MODEL_ATTEMPT`, and the derived
    scores `ai_gateway` can't write itself (`cost_usd`, `embedding_failed` —
    `ai_gateway.tracing.OtelTracer` sets the attributes but must not import
    this package).

    **Every other span kind is ignored here** and exists only in Jaeger. That
    is the point of this class replacing `PostgresSpanProcessor`: the old one
    wrote one INSERT+commit *per span* — every tool call, every `@observe`d
    flow method — on the hot path of every chat turn, and ADR 0010 then built
    daily partitioning plus Parquet-to-RustFS archival plus DuckDB read-back
    purely to contain the growth that caused. Span waterfalls are a debugging
    tool; Jaeger is a better one, and it isn't in the request path.

    What's kept is what has to be *complete* rather than merely
    representative: tokens/cost (billing, `daily_stats`, drift's
    cost-per-attempt) and quality scores (drift, experiment results). Those
    are written whatever the trace sample rate — only the OTLP export to
    Jaeger samples (`_sampler`).

    A span attributes to whichever session id is live: stamped on it directly
    (`observe()`-created spans) or read from `_current_session_id` at
    `on_end` time for spans `ai_gateway` creates with no knowledge of this
    module — safe because `on_end` fires synchronously in the same
    coroutine/task context `span.end()` was called from, and `contextvars`
    propagate through nested `await`s within one task. A span with no session
    either way is dropped rather than written with a null FK."""

    def __init__(self, trace_store_factory: TraceStoreFactory):
        self._trace_store_factory = trace_store_factory

    def on_start(self, span: Span, parent_context: object | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        attrs = dict(span.attributes or {})
        session_id = attrs.get(_SESSION_ATTR) or _current_session_id.get()
        if not session_id:
            return
        kind = _span_kind(attrs)
        if kind not in (SpanKind.MODEL_ATTEMPT, SpanKind.EMBEDDING_FAILURE):
            return
        span_id = f"{span.context.span_id:016x}" if span.context else uuid7()
        usage = (
            _usage_row(span, span_id, session_id, attrs) if kind is SpanKind.MODEL_ATTEMPT else None
        )
        # A span is one kind or the other, never both, so the first match wins.
        score = _cost_score(span_id, session_id, attrs, kind) or _embedding_failed_score(
            span_id, session_id, attrs, kind
        )
        _run_best_effort(self._write(usage, score))

    async def _write(self, usage: LlmUsage | None, score: TraceScore | None) -> None:
        if usage is None and score is None:
            return
        async with self._trace_store_factory() as store:
            if usage is not None:
                await store.add_usage([usage])
            if score is not None:
                await store.add_scores([score])

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _span_kind(attrs: dict) -> SpanKind:
    try:
        return SpanKind(attrs.get(SPAN_KIND_ATTR, SpanKind.FLOW_METHOD.value))
    except ValueError:
        return SpanKind.FLOW_METHOD


def _usage_row(span: ReadableSpan, span_id: str, session_id: str, attrs: dict) -> LlmUsage:
    # `model_attempt` spans are emitted as zero-width markers after the call
    # returns (`ai_gateway.tracing.OtelTracer.on_attempt` starts and ends the
    # span in consecutive statements), so span end-start is 0 for them — the
    # real measurement rides along as the `latency_ms` attribute. Prefer it,
    # and keep the span arithmetic as the fallback for any other span kind
    # that does wrap its work.
    duration_ms = attrs.get("latency_ms")
    if duration_ms is None and span.start_time and span.end_time:
        duration_ms = (span.end_time - span.start_time) / 1_000_000

    started_at = (
        datetime.fromtimestamp(span.start_time / 1e9, tz=UTC).replace(tzinfo=None)
        if span.start_time
        else None
    )
    return LlmUsage(
        id=span_id,
        session_id=session_id,
        model_id=attrs.get("model_id"),
        provider=attrs.get("provider"),
        outcome=attrs.get("outcome"),
        input_tokens=attrs.get("input_tokens"),
        output_tokens=attrs.get("output_tokens"),
        cost_usd=attrs.get("cost_usd"),
        ttft_ms=attrs.get("ttft_ms"),
        duration_ms=duration_ms,
        **({"started_at": started_at} if started_at else {}),
    )


def _cost_score(span_id: str, session_id: str, attrs: dict, kind: SpanKind) -> TraceScore | None:
    if kind is not SpanKind.MODEL_ATTEMPT:
        return None
    cost = attrs.get("cost_usd")
    if cost is None:
        return None
    return TraceScore(
        id=uuid7(),
        session_id=session_id,
        span_id=span_id,
        name=COST_SCORE,
        data_type=ScoreType.NUMERIC,
        value_num=float(cost),
        comment=attrs.get("model_id"),
    )


def _embedding_failed_score(
    span_id: str, session_id: str, attrs: dict, kind: SpanKind
) -> TraceScore | None:
    """Turn an `EMBEDDING_FAILURE` span (emitted by `ai_gateway.embeddings`)
    into a score, the same exporter-side derivation `_cost_score` does — and for
    the same reason: `ai_gateway` can't call `score_current_trace` itself.

    Worth scoring rather than leaving as just a span: `embed_text` swallows the
    error and its callers degrade to an empty retrieval channel, so without a
    score a broken embedder is indistinguishable from a query that legitimately
    matched nothing. CATEGORICAL on the model id so a dashboard can slice by
    which model is failing."""
    if kind is not SpanKind.EMBEDDING_FAILURE:
        return None
    return TraceScore(
        id=uuid7(),
        session_id=session_id,
        span_id=span_id,
        name=EMBEDDING_FAILED_SCORE,
        data_type=ScoreType.CATEGORICAL,
        value_str=attrs.get("model_id"),
        # The emitter reports the cause as an attribute (already PII-redacted).
        comment=attrs.get("error"),
    )


def set_current_session(session_id: str | None) -> object:
    """Bind `session_id` onto the current context so spans started within it
    (and `score_current_trace` calls) attribute to that session. Returns the
    `contextvars.Token` for `reset_current_session`."""
    return _current_session_id.set(session_id)


def reset_current_session(token: object) -> None:
    _current_session_id.reset(token)  # type: ignore[arg-type]


def _hatchet_run_id() -> str | None:
    """The id of the Hatchet task this code is running inside, if any.

    `HatchetInstrumentor`'s span processor stamps `hatchet.*` onto every span
    created within a step-run context (ADR 0021), so reading it off the
    current span is how a session adopts the run id without `observability`
    importing `orchestrator`. Returns `None` for the entry points that aren't
    tasks — `just eval`, `just ingest` — which is why the caller still needs
    a generated-id fallback."""
    span = trace.get_current_span()
    context = span.get_span_context() if span else None
    if not context or not context.is_valid:
        return None
    attributes = getattr(span, "attributes", None) or {}
    run_id = attributes.get(_HATCHET_RUN_ID_ATTR)
    return str(run_id) if run_id else None


@asynccontextmanager
async def open_session(
    kind: TraceSessionKind,
    *,
    user_id: int | None = None,
    thread_id: str | None = None,
    request_id: str | None = None,
    eval_run_id: str | None = None,
) -> AsyncIterator[str | None]:
    """Open a root `trace_sessions` row for one logical interaction (a chat
    turn — `api.chat_task`; or one eval case run — `evals.runner._score_case`,
    `kind=EVAL`, `user_id=None`, `eval_run_id` set when the case ran as part
    of an admin-triggered `EvalRun`) and bind it as the current session for
    the `async with` block, so every usage row/score produced inside — by
    `ai_gateway`'s `OtelTracer`, by `score_current_trace` — attributes to it.

    The session id is Hatchet's `workflow_run_id` when the caller is running
    inside a task, so one id resolves in Jaeger *and* the Hatchet dashboard
    *and* this database; otherwise a generated `uuid7()` (ADR 0021).

    Yields `None` (a no-op) when tracing isn't configured or opening/closing
    the session fails — best-effort, same as every other function here: a
    tracing outage must never block the request it's wrapping. Roll-up
    aggregates (`total_cost_usd`/`total_tokens`/`span_count`) are left
    `None`/`0` on close deliberately: usage rows are written by
    fire-and-forget background tasks that may still be in flight when the
    session closes, so a `finish()`-time count is never reliable. `/admin`
    computes the same aggregates live from `llm_usage`
    (`TraceStore.aggregate_for_sessions`) at read time instead, once every
    write has long since landed.

    **Not sampled.** It used to be, per-session, because a span attributed to
    its session through a contextvar rather than OTel's parent tree, so an
    OTel `Sampler` could have left a session with gaps. Both halves of that
    changed (ADR 0021): Hatchet's instrumentation gives a real parent tree, so
    a `ParentBased` sampler on the OTLP exporter is coherent by construction;
    and what lands here now is billing and quality data, which has to be
    complete to be worth anything. Sampling applies to the Jaeger export only
    (`_otel_sample_rate`)."""
    if not _enabled():
        yield None
        return
    _ensure_configured()
    factory = _session_store_factory
    if factory is None:
        yield None
        return

    session_id: str | None = None
    try:
        async with factory() as store:
            row = await store.create(
                TraceSession(
                    **({"id": run_id} if (run_id := _hatchet_run_id()) else {}),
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
        # Land the fire-and-forget usage/score writes emitted during the
        # session before returning — a Hatchet task's loop stops advancing
        # them once its coroutine returns (ADR 0020).
        await drain_pending_writes()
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


@contextmanager
def span(name: str, *, kind: SpanKind = SpanKind.FLOW_METHOD) -> Iterator[None]:
    """`observe` as a block instead of a decorator — for instrumenting a *step
    inside* a function without splitting it into one function per step. Same
    no-op-when-unconfigured, never-swallow contract.

    This is what makes a step's own wall-clock time visible: an awaited call
    inside a larger span otherwise contributes only to the parent's duration,
    so a trace shows "retrieval took 4s" with no way to tell which channel
    spent it."""
    tracer = _tracer()
    if tracer is None:
        yield
        return
    with tracer.start_as_current_span(name) as sp:
        _stamp_session(sp, kind)
        try:
            yield
        except Exception as exc:
            sp.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


async def traced(name: str, coro: Awaitable[T], *, kind: SpanKind = SpanKind.FLOW_METHOD) -> T:
    """Await `coro` inside its own span. Exists for `asyncio.gather` fan-outs
    (the retrieval channels), where the concurrent steps are awaitables rather
    than call sites a decorator or `with` block can wrap — without it, N
    concurrent channels collapse into one opaque parent span and the slow one
    is unidentifiable."""
    with span(name, kind=kind):
        return await coro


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
