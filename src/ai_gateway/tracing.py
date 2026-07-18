"""Tracing / observability hooks for the gateway.

Every gateway call emits lifecycle events (start, per-model attempt, end)
carrying model id, latency, token usage, and estimated cost (see
`ai_gateway.pricing`) — pillar-1 metrics per ai.md §8. `chat()` populates
`input_tokens`/`output_tokens`/`cost_usd` from the provider's
`usage_metadata` on success (schema/tool calls or providers that don't
report usage leave them `None` rather than guessing); `stream()` populates
`ttft_ms` (time to first token) in addition to `latency_ms` (time to last
token / total call time), since only a streamed call has a meaningful gap
between the two.

`LoggingTracer` is the first real backend: one JSON line per lifecycle event
on a dedicated `ai_gateway.tracing` logger, so `get_gateway()` events are
queryable in `logs/app.log` today (see api.app's handler setup) with
no import back into the business-domain packages — the logger just inherits whatever
handlers/formatters/context filters (request/thread/user id) the host app
already attached to the root logger. `event.error` is redacted with
`pkg.utils.redact_pii` (the same pattern set `ai_gateway.guardrails.PIIRedactor`
uses) before it's logged, in case a provider ever echoes part of the input
back in an error message. `CallEvent.input`/`.output` (the full prompt this
attempt saw, system prompt included, and the parsed reply — see
`message_utils.format_messages_for_trace`/`result_text`) are deliberately
*not* written to `LoggingTracer`'s payload — full conversation text has no
business in plaintext log files — only `OtelTracer` attaches them (redacted,
same policy `observability.otel.update_current_observation` holds at the
flow level) onto the `MODEL_ATTEMPT`/`KV_CACHE_HIT` span itself, where
`/admin`'s access control and redaction actually apply.

A cache hit (`ai_gateway.gateway.AIGateway.chat`'s early-return branch, see
`ai_gateway.cache`) short-circuits *before* the fallback loop, so it never
emits a `CallEvent` and is invisible to both `LoggingTracer` and the
LangChain-level auto-instrumentation (TutorFlow's `@observe` spans / the
LangGraph `CallbackHandler` in api.app only see an actual
`client.ainvoke`, which a cache hit never makes). `GatewayTracer.on_cache_hit`
is the dedicated hook for that case, logged by `LoggingTracer` like any other
event — grep `logs/app.log` for `"event": "cache_hit"` — and, unlike the
Langfuse-only tracer this replaced, also given its own `OtelTracer` span
(`cache_hit`, tagged `KV_CACHE_HIT` — this hook only ever fires for the
gateway's exact-match `KVCache` slot; the embedding-similarity `SemanticCache`
would emit its own `SEMANTIC_CACHE_HIT` span, since it's used standalone rather
than through this hook, but no live call path uses it today — ADR 0006), since
a cache hit is real information worth
seeing in the `/admin` waterfall even though it isn't a model attempt; that
span carries the same `input`/`output` attributes a `MODEL_ATTEMPT` span
would have, so "what got served from cache" is visible without following
the FK back to whatever earlier call originally populated the cache entry.
"""

import contextvars
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace

from pkg.utils import redact_pii

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallEvent:
    """One model attempt inside a gateway call. `input`/`output` (see
    `message_utils.format_messages_for_trace`/`result_text`) are the exact
    prompt this attempt saw (system prompt included) and the parsed reply
    (text, or `[tool_calls: ...]` when the model's whole reply is a tool
    request) — only `OtelTracer` does anything with them (redacted onto the
    span); `LoggingTracer` ignores both."""

    model_id: str
    provider: str
    outcome: str  # "success" | "failure" | "skipped_circuit_open"
    latency_ms: float | None = None
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    ttft_ms: float | None = None  # time to first token; streaming calls only
    input: str | None = None
    output: str | None = None


class GatewayTracer(Protocol):
    """Contract for trace backends. Hooks must never raise into the call path."""

    def on_call_start(
        self,
        model_chain: list[str],
        *,
        prompt_chars: int | None = None,
        model_chain_name: str | None = None,
    ) -> None: ...

    def on_attempt(self, event: CallEvent) -> None: ...

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None: ...

    def on_cache_hit(
        self,
        model_chain: list[str],
        *,
        input: str | None = None,
        output: str | None = None,
        model_chain_name: str | None = None,
    ) -> None: ...


class NullTracer:
    """No-op tracer: drops every event. Still the default `AIGateway()`
    constructor arg (e.g. for tests); `get_gateway()` wires `LoggingTracer`
    instead so the app's real gateway calls are actually observable."""

    def on_call_start(
        self,
        model_chain: list[str],
        *,
        prompt_chars: int | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        return None

    def on_attempt(self, event: CallEvent) -> None:
        return None

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        return None

    def on_cache_hit(
        self,
        model_chain: list[str],
        *,
        input: str | None = None,
        output: str | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        return None


_tracing_logger = logging.getLogger("ai_gateway.tracing")


class LoggingTracer:
    """Structured-log exporter: one JSON line per lifecycle event, logged
    through the standard `logging` module so it picks up whatever handlers
    the host app configured (console/file, request-id filter, level) without
    `ai_gateway` depending on the business-domain packages' app wiring at all."""

    def on_call_start(
        self,
        model_chain: list[str],
        *,
        prompt_chars: int | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        _tracing_logger.info(
            json.dumps(
                {
                    "event": "call_start",
                    "model_chain": model_chain,
                    "model_chain_name": model_chain_name,
                    "prompt_chars": prompt_chars,
                }
            )
        )

    def on_attempt(self, event: CallEvent) -> None:
        error = redact_pii(event.error)[0] if event.error else None
        payload = {
            "event": "attempt",
            "model_id": event.model_id,
            "provider": event.provider,
            "outcome": event.outcome,
            "latency_ms": event.latency_ms,
            "input_tokens": event.input_tokens,
            "output_tokens": event.output_tokens,
            "cost_usd": event.cost_usd,
            "ttft_ms": event.ttft_ms,
            "error": error,
        }
        level = logging.INFO if event.outcome == "success" else logging.WARNING
        _tracing_logger.log(level, json.dumps(payload))

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        level = logging.INFO if succeeded else logging.WARNING
        _tracing_logger.log(
            level, json.dumps({"event": "call_end", "succeeded": succeeded, "attempts": attempts})
        )

    def on_cache_hit(
        self,
        model_chain: list[str],
        *,
        input: str | None = None,
        output: str | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        # `input`/`output` deliberately omitted — see the module docstring.
        _tracing_logger.info(
            json.dumps(
                {
                    "event": "cache_hit",
                    "model_chain": model_chain,
                    "model_chain_name": model_chain_name,
                }
            )
        )


# Attribute key carrying a span's `storages.postgres.models.SpanKind` value
# (a plain string, e.g. "MODEL_ATTEMPT"/"KV_CACHE_HIT") — the one piece of the
# Postgres-exporter contract `ai_gateway` needs to know about. It's a bare
# string constant, not an import of the enum itself (that lives in
# `storages`, off limits here); `observability.otel`
# imports this constant and parses the value back into `SpanKind`.
SPAN_KIND_ATTR = "span.kind"
_MODEL_ATTEMPT_KIND = "MODEL_ATTEMPT"
_KV_CACHE_HIT_KIND = "KV_CACHE_HIT"
_GATEWAY_CALL_KIND = "GATEWAY_CALL"
# Emitted by `ai_gateway.embeddings.embed_text` when a model in the chain fails
# (see `_EMBEDDING_FAILED_SCORE`). Only failures get a span: an embed runs once
# per query per retrieval channel — and once per chunk during ingestion — so
# spanning every success would swamp the trace for no signal.
_EMBEDDING_FAILURE_KIND = "EMBEDDING_FAILURE"
# The cache round-trips around a `chat()` call. `_KV_CACHE_HIT_KIND` above
# marks a *served* reply (a point event, carrying the served input/output);
# these two bound the lookup and the write, which cost real time on the
# request path whether or not they hit — a miss used to be entirely invisible,
# so a slow Redis showed up only as unexplained latency inside `chat()`.
_CACHE_LOOKUP_KIND = "CACHE_LOOKUP"
_CACHE_WRITE_KIND = "CACHE_WRITE"

# Holds the in-flight `gateway_call` span (+ the OTel context token to detach
# it with) between `on_call_start` and `on_call_end` — a `ContextVar`, not an
# `OtelTracer` instance attribute, since `get_gateway()` builds exactly one
# `OtelTracer` shared by every request; concurrent `chat()`/`stream()` calls
# run in different asyncio tasks and must not see each other's span.
_call_context: contextvars.ContextVar[tuple[otel_trace.Span, object] | None] = (
    contextvars.ContextVar("ai_gateway_call_context", default=None)
)

# Score name the Postgres exporter (`observability.otel`) derives
# from a `MODEL_ATTEMPT` span's `cost_usd` attribute — kept here (rather
# than inline in the exporter) since it's the shared name both sides of that
# split (`ai_gateway`'s span attribute, `observability`'s score row) must agree on.
_COST_SCORE = "cost_usd"

# Score name the Postgres exporter derives from an `EMBEDDING_FAILURE` span —
# same ai_gateway-emits-the-span / observability-derives-the-score split as
# `_COST_SCORE`, since `ai_gateway` must not import `observability` to score
# directly. This exists because `embed_text` deliberately never raises: a failed
# embed degrades to an empty retrieval channel, which is indistinguishable from
# "nothing matched" unless the failure is reported somewhere. CATEGORICAL, with
# the failing `"<provider>:<model>"` id as its value, so a dashboard can slice
# by model rather than only seeing that *something* broke.
_EMBEDDING_FAILED_SCORE = "embedding_failed"


def _text_attr(text: str | None) -> str | None:
    return redact_pii(text)[0] if text else None


@contextmanager
def gateway_span(name: str, kind: str, **attributes: object) -> Iterator[otel_trace.Span]:
    """Wrap a block of gateway work in an OTel span — `ai_gateway`'s local twin
    of `observability.otel.span` (which it must not import).

    Deliberately *not* a `GatewayTracer` method: that Protocol models the
    call/attempt *lifecycle* as point events, and every backend implements all
    of them. This measures the duration of one step, which has no lifecycle and
    nothing meaningful to say to `LoggingTracer`. Same no-op-when-unconfigured
    contract as `OtelTracer` — the ambient global tracer drops every span
    unless `observability.otel.configure()` has registered a real provider, so
    the offline test suite is unaffected.

    Best-effort like everything else here: the yielded span is a no-op stand-in
    if span creation itself fails, so a tracing fault can never break the cache
    round-trip it's measuring."""
    tracer = otel_trace.get_tracer("ai_gateway.tracing")
    try:
        span = tracer.start_span(name, attributes={SPAN_KIND_ATTR: kind, **attributes})
    except Exception:  # noqa: BLE001 — measurement must never break the traced call
        logger.debug("otel %s span start failed", name, exc_info=True)
        yield otel_trace.INVALID_SPAN
        return
    # `use_span` records the exception and sets ERROR status on the way out,
    # then re-raises — the caller's own error handling is unchanged.
    with otel_trace.use_span(span, end_on_exit=True):
        yield span


class OtelTracer:
    """Emits each call/attempt/cache-hit as an OpenTelemetry span via the
    plain OTel API — replaces `LangfuseCostTracer` (ADR 0008). Takes an
    optional `tracer` (DI, same shape as `AIGateway(cache=..., tracer=...)`
    itself — `.claude/rules/architecture.md`); defaults to
    `opentelemetry.trace.get_tracer(...)`, which returns a proxy that
    forwards to whatever `TracerProvider` is registered globally
    (`observability.otel.configure()` sets it at startup). Either way this
    class needs no reference to `observability` (or the business-domain packages) at all, and
    is a safe no-op when tracing isn't configured — the ambient default
    tracer drops every span. A span carries `cost_usd` as a plain attribute
    rather than emitting a score directly (`ai_gateway` cannot call
    `observability.otel.score_current_trace` — that would make it depend on
    a sibling standalone package); the Postgres exporter derives the
    `cost_usd` `TraceScore` from a `MODEL_ATTEMPT` span's attribute instead,
    the same "compute it once, for free" value `LangfuseCostTracer` used to
    score directly.

    `on_call_start`/`on_call_end` bound one `GATEWAY_CALL` span per
    `chat()`/`stream()` invocation (the fallback-chain attempt sequence),
    with every `on_attempt` call in between nesting its `MODEL_ATTEMPT` span
    underneath — the same "one call, many attempts (including failed ones)"
    shape Langfuse's waterfall shows. The two calls aren't nested method
    calls themselves, so the span is threaded between them via a
    `ContextVar` (`_call_context`), not a local variable/instance
    attribute — `OtelTracer` is one long-lived instance shared by every
    request (`get_gateway()`), so an instance attribute would race across
    concurrent calls."""

    def __init__(self, tracer: otel_trace.Tracer | None = None):
        self._tracer = tracer or otel_trace.get_tracer("ai_gateway.tracing")

    def on_call_start(
        self,
        model_chain: list[str],
        *,
        prompt_chars: int | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        # Opens the `GATEWAY_CALL` span bounding one fallback-chain attempt
        # sequence and attaches it as the *ambient* OTel context (not just
        # `start_as_current_span`'s `with` block, since this call and
        # `on_call_end` are two separate, non-nested method calls) so every
        # `model_attempt` span `on_attempt` creates in between nests under
        # it — matching Langfuse's waterfall shape (one call, many attempts).
        try:
            attributes = {
                SPAN_KIND_ATTR: _GATEWAY_CALL_KIND,
                "model_chain": list(model_chain),
                **({"prompt_chars": prompt_chars} if prompt_chars is not None else {}),
                **({"model_chain_name": model_chain_name} if model_chain_name else {}),
            }
            span = self._tracer.start_span("gateway_call", attributes=attributes)
            token = otel_context.attach(otel_trace.set_span_in_context(span))
            _call_context.set((span, token))
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel gateway_call span start failed", exc_info=True)

    def on_attempt(self, event: CallEvent) -> None:
        try:
            error = redact_pii(event.error)[0] if event.error else None
            input_attr = _text_attr(event.input)
            output_attr = _text_attr(event.output)
            attributes = {
                SPAN_KIND_ATTR: _MODEL_ATTEMPT_KIND,
                "model_id": event.model_id,
                "provider": event.provider,
                "outcome": event.outcome,
                **({"latency_ms": event.latency_ms} if event.latency_ms is not None else {}),
                **({"input_tokens": event.input_tokens} if event.input_tokens is not None else {}),
                **(
                    {"output_tokens": event.output_tokens}
                    if event.output_tokens is not None
                    else {}
                ),
                **({"cost_usd": event.cost_usd} if event.cost_usd is not None else {}),
                **({"ttft_ms": event.ttft_ms} if event.ttft_ms is not None else {}),
                **({"error": error} if error else {}),
                **({"input": input_attr} if input_attr else {}),
                **({"output": output_attr} if output_attr else {}),
            }
            span = self._tracer.start_span("model_attempt", attributes=attributes)
            span.end()
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel model_attempt span failed", exc_info=True)

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        current = _call_context.get()
        if current is None:
            return
        span, token = current
        try:
            span.set_attribute("outcome", "success" if succeeded else "failure")
            span.set_attribute("attempts", attempts)
            span.end()
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel gateway_call span end failed", exc_info=True)
        finally:
            try:
                otel_context.detach(token)
            except Exception:  # noqa: BLE001 — same best-effort contract
                logger.debug("otel gateway_call context detach failed", exc_info=True)
            _call_context.set(None)

    def on_cache_hit(
        self,
        model_chain: list[str],
        *,
        input: str | None = None,
        output: str | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        try:
            input_attr = _text_attr(input)
            output_attr = _text_attr(output)
            attributes = {
                SPAN_KIND_ATTR: _KV_CACHE_HIT_KIND,
                "model_chain": list(model_chain),
                **({"model_chain_name": model_chain_name} if model_chain_name else {}),
                **({"input": input_attr} if input_attr else {}),
                **({"output": output_attr} if output_attr else {}),
            }
            span = self._tracer.start_span("cache_hit", attributes=attributes)
            span.end()
        except Exception:  # noqa: BLE001 — measurement must never break the traced call
            logger.debug("otel cache_hit span failed", exc_info=True)


class CompositeTracer:
    """Fans one lifecycle event out to several `GatewayTracer`s. Lets
    `get_gateway()` combine `LoggingTracer` (structured logs, always on)
    with `OtelTracer` (OTel spans, keyless no-op) without either
    backend knowing about the other. A sub-tracer raising never breaks the
    call path or the remaining sub-tracers — each is isolated individually,
    on top of each backend's own internal best-effort contract."""

    def __init__(self, tracers: list[GatewayTracer]):
        self._tracers = tracers

    def _fan_out(self, method: str, *args: object, **kwargs: object) -> None:
        for tracer in self._tracers:
            try:
                getattr(tracer, method)(*args, **kwargs)
            except Exception:  # noqa: BLE001 — a tracer must never break the traced call
                logger.debug("tracer %r.%s failed", tracer, method, exc_info=True)

    def on_call_start(
        self,
        model_chain: list[str],
        *,
        prompt_chars: int | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        self._fan_out(
            "on_call_start",
            model_chain,
            prompt_chars=prompt_chars,
            model_chain_name=model_chain_name,
        )

    def on_attempt(self, event: CallEvent) -> None:
        self._fan_out("on_attempt", event)

    def on_call_end(self, *, succeeded: bool, attempts: int) -> None:
        self._fan_out("on_call_end", succeeded=succeeded, attempts=attempts)

    def on_cache_hit(
        self,
        model_chain: list[str],
        *,
        input: str | None = None,
        output: str | None = None,
        model_chain_name: str | None = None,
    ) -> None:
        self._fan_out(
            "on_cache_hit",
            model_chain,
            input=input,
            output=output,
            model_chain_name=model_chain_name,
        )
