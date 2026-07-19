"""AI Gateway: single entry point for every LLM call in the system.

Responsibilities:
- Multi-provider support via LangChain's `init_chat_model` — model IDs are
  "<provider>:<model>" strings (e.g. "openai:gpt-4o-mini"), so adding a
  provider is a dependency + API key, not a code change.
- Fallback chains: callers pass (or inherit) an ordered list of models; the
  gateway tries each until one succeeds.
- Per-model circuit breaker: a model that keeps failing is skipped (fail
  fast) until its recovery window elapses, without penalizing sibling
  models from the same provider.
- Bounded retry with exponential backoff for transient errors (rate-limit
  throttling, timeouts, connection errors) within a single model attempt.
  Server outages (HTTP >=500) and budget/token-limit exhaustion skip retry
  entirely and fall back to the next model in the chain immediately
  (`pkg.utils.is_transient`).

Everything provider-shape-specific (client construction, thinking kwargs,
message transforms) lives in sibling modules — `client_factory`,
`model_selection`, `thinking`, `message_utils` — so this file stays focused
on the fallback/retry/circuit-breaker orchestration itself.
"""

import asyncio
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, AsyncIterator, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from pydantic import BaseModel

from ai_gateway.cache import KVCache
from ai_gateway.circuit_breaker import (
    BreakerDetail,
    CircuitBreaker,
    CircuitBreakerStore,
    CircuitOpenError,
    CircuitState,
)
from ai_gateway.client_factory import build_chat_model, parse_provider, structured_output_method
from ai_gateway.errors import AllProvidersFailedError
from ai_gateway.message_utils import (
    apply_prompt_caching,
    format_messages_for_trace,
    latest_human_text,
    messages_have_image,
    prompt_chars,
    result_text,
    usage_from_result,
    was_truncated,
    wrap_tool_outputs,
)
from ai_gateway.model_selection import candidate_models, clamp_max_tokens, resolve_chain_name
from ai_gateway.models import estimate_tokens
from ai_gateway.pricing import estimate_cost_usd
from ai_gateway.settings import Settings, get_settings
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from ai_gateway.tracing import (
    _CACHE_LOOKUP_KIND,
    _CACHE_WRITE_KIND,
    CallEvent,
    CompositeTracer,
    GatewayTracer,
    LoggingTracer,
    NullTracer,
    OtelTracer,
    gateway_span,
)
from pkg.utils import exponential_backoff_delay, is_meaningful_query, is_transient, parse_model_id
from storages.providers import get_chat_cache_store, get_circuit_breaker_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamChunk:
    """One item from `AIGateway.stream()`.

    `text` carries a content delta as it arrives (mirrors the plain-`str`
    shape `stream()` used to yield directly). After the underlying provider
    stream completes, `stream()` yields exactly one trailing marker chunk
    (`text=None`) carrying the end-of-stream facts a caller can't see from
    the deltas alone: `truncated` (did the provider stop because it hit the
    output-token cap — the signal `RagFlow`'s continuation loop reads) and,
    *only when `tools` was passed*, `tool_calls` set to whatever the
    accumulated `tool_call_chunks` resolved to (`[]` if the model answered in
    plain text without calling one). Without `tools`, `tool_calls` stays
    `None` on that marker — a streamed response only exposes tool calls once
    every delta has merged, so the marker is the only place they can surface.
    """

    text: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    truncated: bool = False


@dataclass(frozen=True)
class LastCallUsage:
    """Which model served the most recent successful `chat()`/`stream()` call
    on this asyncio task, and its token counts — a lightweight side channel
    for a caller (e.g. `RagFlow`) that wants to accumulate usage across a
    turn's several gateway calls without `chat()`/`stream()` changing their
    long-established return shape (a plain `AIMessage`/`BaseModel`, an
    `AsyncIterator[StreamChunk]`), which every existing call site across the
    business-domain packages depends on."""

    model_id: str
    input_tokens: int | None
    output_tokens: int | None


# contextvars, not a plain module global: concurrent chat turns (each its own
# asyncio task, e.g. two threads streaming at once) must never see each
# other's usage — same reasoning as `tools.documents.search`'s
# `principal_ids_var`.
_LAST_CALL_USAGE: ContextVar[LastCallUsage | None] = ContextVar("_last_call_usage", default=None)


def get_last_call_usage() -> LastCallUsage | None:
    """The `LastCallUsage` set by the most recent successful `chat()`/
    `stream()` call on this task, or `None` if none has completed yet."""
    return _LAST_CALL_USAGE.get()


def _with_gateway_provider_metadata(invoke_kwargs: dict[str, Any], provider: str) -> dict[str, Any]:
    """Tag the call with the gateway's own provider id, additively.

    Providers riding the OpenAI wire format (OpenRouter, Alibaba, AnyAPI,
    Groq, GitHub — see `client_factory.py`) invoke a real `ChatOpenAI`
    client, whose LangChain-standard `ls_provider` tracing field is always
    "openai" regardless of `base_url`. Rather than overwrite that field —
    other tooling may rely on it reflecting the actual LangChain integration
    class — this adds `gateway_provider` as a sibling metadata key so traces
    (e.g. in Langfuse) can distinguish "openai" the integration from the
    account it actually billed.
    """
    config = dict(invoke_kwargs.get("config") or {})
    config["metadata"] = {**config.get("metadata", {}), "gateway_provider": provider}
    return {**invoke_kwargs, "config": config}


class AIGateway:
    def __init__(
        self,
        settings: Settings | None = None,
        cache: KVCache | None = None,
        tracer: GatewayTracer | None = None,
        circuit_breaker_store: CircuitBreakerStore | None = None,
    ):
        self._settings = settings or get_settings()
        self._breakers: dict[str, CircuitBreaker] = {}
        self._clients: dict[tuple[str, float, bool, int, int | None], BaseChatModel] = {}
        # Cache and circuit-breaker persistence are optional (None = no
        # caching / in-memory-only breakers); the tracer defaults to a no-op.
        self._cache = cache
        self._circuit_breaker_store = circuit_breaker_store
        self._tracer = tracer or NullTracer()

    def add_tracer(self, tracer: GatewayTracer) -> None:
        """Compose an additional tracer onto this instance's existing one,
        fanning every lifecycle event out to both, without displacing
        whatever tracer (Logging/Langfuse, or the default `NullTracer`) the
        instance was already built with — e.g. the eval runner attaches a
        tracer that records which model actually served each call, for
        failure reporting.
        """
        self._tracer = CompositeTracer([self._tracer, tracer])

    # -- public API ----------------------------------------------------------

    async def chat(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str] | None = None,
        temperature: float = 0.0,
        schema: type[BaseModel] | None = None,
        tools: Sequence[Any] | None = None,
        tool_choice: str | None = None,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
        max_tokens: int | None = None,
        **invoke_kwargs: Any,
    ) -> AIMessage | BaseModel:
        """Run a completion, falling back across the model chain.

        With `schema`, output is parsed into that Pydantic model via the
        provider's structured-output support. With `tools`, the chain is
        first narrowed to models that support tool-calling, and each client
        is bound to those tools before invocation; `tool_choice` (e.g.
        `"required"`) forces the model to call a tool rather than answering
        directly — a no-op without `tools`, and passed straight to
        `bind_tools` so each provider applies its own normalization. With
        `thinking=True`, each
        model that has a known extended-thinking mode (currently Anthropic,
        Google) runs it with a budget of `thinking_budget_tokens`; models
        with no such mode ignore the flag. Not wired into any task/tier yet —
        pass it explicitly per call until routing policy is decided.
        `max_tokens` caps output length at the client (a universal LangChain
        chat-model kwarg); `None` leaves the provider default in place, and
        each attempt clamps it to that model's own completion ceiling
        (`model_selection.clamp_max_tokens`) since a fallback chain can mix
        models with very different ceilings. The chain is also narrowed to
        models whose context window fits the (character-estimated) prompt
        plus the output reserve — `max_tokens` if set, else the model's own
        ceiling — see `models.py`.
        """
        chars = prompt_chars(messages)
        trace_input = format_messages_for_trace(messages)
        candidates = candidate_models(
            self._settings,
            model_chain,
            require_tools=bool(tools),
            require_vision=messages_have_image(messages),
            prompt_tokens=estimate_tokens(chars),
            max_tokens=max_tokens,
        )
        logger.debug("chat(): candidate models=%s", candidates)
        chain_name = resolve_chain_name(model_chain, self._settings)
        # Tool calls and extended reasoning carry state the cache key doesn't
        # cover; plain-text and structured (schema) calls are both safe to
        # cache — schema is part of the key so a hit round-trips as the same
        # typed result the caller expects. `is_meaningful_query` is judged on
        # `latest_human_text`, not the full prompt (`prompt_chars`) — the
        # system prompt ahead of it is always long enough to pass any length
        # check regardless of how short/generic the human turn itself was,
        # e.g. "hi" or "thanks" — see `pkg.utils.is_meaningful_query`.
        cacheable = (
            self._cache is not None
            and not tools
            and not thinking
            and is_meaningful_query(latest_human_text(messages))
        )
        if cacheable:
            # Spanned hit *or* miss: the lookup is a network round-trip on the
            # request path either way, and `on_cache_hit` below only fires on a
            # hit — so a slow or failing cache was previously invisible, showing
            # up as unexplained latency attributed to `chat()` itself.
            with gateway_span("cache_lookup", _CACHE_LOOKUP_KIND) as span:
                try:
                    cached = await self._cache.get(
                        messages, model_chain=candidates, temperature=temperature, schema=schema
                    )
                    span.set_attribute("outcome", "hit" if cached is not None else "miss")
                except Exception as exc:  # noqa: BLE001 — cache is best-effort, never blocks the call
                    logger.warning("Cache get failed, proceeding without cache: %s", exc)
                    span.set_attribute("outcome", "error")
                    cached = None
            if cached is not None:
                self._tracer.on_cache_hit(
                    candidates,
                    input=trace_input,
                    output=result_text(cached),
                    model_chain_name=chain_name,
                )
                return cached

        self._tracer.on_call_start(
            candidates,
            prompt_chars=chars,
            model_chain_name=chain_name,
        )
        attempts: dict[str, str] = {}
        for model_id in candidates:
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(model_id)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                self._tracer.on_attempt(
                    CallEvent(model_id, provider, "skipped_circuit_open", error=str(exc))
                )
                continue

            start = time.monotonic()
            try:
                result, raw_usage = await self._invoke_with_retry(
                    model_id,
                    messages,
                    temperature,
                    schema,
                    tools,
                    tool_choice,
                    invoke_kwargs,
                    thinking=thinking,
                    thinking_budget_tokens=thinking_budget_tokens,
                    max_tokens=clamp_max_tokens(model_id, max_tokens, self._settings),
                )
            except Exception as exc:  # noqa: BLE001 — classified below
                await breaker.record_failure()
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                self._tracer.on_attempt(
                    CallEvent(
                        model_id,
                        provider,
                        "failure",
                        latency_ms=(time.monotonic() - start) * 1000,
                        error=f"{type(exc).__name__}: {exc}",
                        input=trace_input,
                    )
                )
                logger.warning("Model %s failed, trying next in chain: %s", model_id, exc)
                continue

            await breaker.record_success()
            logger.info("AI call succeeded: model=%s", model_id)
            # A schema call's `result` is the parsed Pydantic model, not an
            # AIMessage — `raw_usage` carries the underlying AIMessage's
            # usage_metadata instead (see `_invoke_with_retry`), since
            # `usage_from_result` has nothing to read off the parsed object.
            input_tokens, output_tokens = (
                (raw_usage.get("input_tokens"), raw_usage.get("output_tokens"))
                if raw_usage
                else usage_from_result(result)
            )
            _LAST_CALL_USAGE.set(LastCallUsage(model_id, input_tokens, output_tokens))
            self._tracer.on_attempt(
                CallEvent(
                    model_id,
                    provider,
                    "success",
                    latency_ms=(time.monotonic() - start) * 1000,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=estimate_cost_usd(model_id, input_tokens, output_tokens),
                    input=trace_input,
                    output=result_text(result),
                )
            )
            self._tracer.on_call_end(succeeded=True, attempts=len(attempts) + 1)
            if cacheable and isinstance(result, (AIMessage, BaseModel)):
                with gateway_span("cache_write", _CACHE_WRITE_KIND) as span:
                    try:
                        await self._cache.set(
                            messages,
                            result,
                            model_chain=candidates,
                            temperature=temperature,
                            schema=schema,
                        )
                    except Exception as exc:  # noqa: BLE001 — cache is best-effort, never blocks the call
                        logger.warning("Cache set failed, ignoring: %s", exc)
                        span.set_attribute("outcome", "error")
            return result

        self._tracer.on_call_end(succeeded=False, attempts=len(attempts))
        raise AllProvidersFailedError(attempts)

    async def stream(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str] | None = None,
        temperature: float = 0.0,
        tools: Sequence[Any] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        **invoke_kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream `StreamChunk`s. Falls back to the next model only if the
        current one fails before emitting its first token — after that, a
        mid-stream error propagates (the client already saw partial output).

        Unlike `chat()`, a streamed call has a meaningful gap between first
        and last token, so the emitted `CallEvent` carries both `ttft_ms`
        (time to first token) and `latency_ms` (time to last token / total
        call time) — no token/cost fields, since provider `astream` chunks
        don't reliably carry `usage_metadata` across providers. `max_tokens`
        caps output length, same as `chat()` (clamped per model, same reason),
        and also narrows the chain to models whose context window fits the
        estimated prompt — see `chat()`.

        With `tools`, the chain is first narrowed to tool-capable models (same
        as `chat()`) and each client is bound to those tools before invocation;
        `tool_choice` is forwarded to `bind_tools` the same way. Provider
        `astream` chunks carrying a partial tool call arrive as
        `tool_call_chunks`, which LangChain's `AIMessageChunk.__add__` merges
        across the whole stream — accumulated here and, once the stream ends,
        surfaced as one trailing `StreamChunk(tool_calls=...)` (see
        `StreamChunk`'s docstring). Without `tools` that marker is never
        yielded, matching the pre-tools contract.
        """
        chars = prompt_chars(messages)
        trace_input = format_messages_for_trace(messages)
        candidates = candidate_models(
            self._settings,
            model_chain,
            require_tools=bool(tools),
            prompt_tokens=estimate_tokens(chars),
            max_tokens=max_tokens,
        )
        logger.debug("stream(): candidate models=%s", candidates)
        self._tracer.on_call_start(
            candidates,
            prompt_chars=chars,
            model_chain_name=resolve_chain_name(model_chain, self._settings),
        )
        attempts: dict[str, str] = {}
        for model_id in candidates:
            provider, _ = parse_model_id(model_id)
            breaker = self._breaker(model_id)
            try:
                await breaker.acquire()
            except CircuitOpenError as exc:
                attempts[model_id] = str(exc)
                self._tracer.on_attempt(
                    CallEvent(model_id, provider, "skipped_circuit_open", error=str(exc))
                )
                continue

            client: Any = self._client(
                model_id,
                temperature,
                max_tokens=clamp_max_tokens(model_id, max_tokens, self._settings),
            )
            if tools:
                client = client.bind_tools(
                    tools, **({"tool_choice": tool_choice} if tool_choice else {})
                )
            cached_messages = apply_prompt_caching(
                wrap_tool_outputs(messages), parse_provider(provider)
            )
            start = time.monotonic()
            ttft_ms: float | None = None
            emitted = False
            accumulated: AIMessageChunk | None = None
            try:
                call_kwargs = _with_gateway_provider_metadata(invoke_kwargs, provider)
                async for chunk in client.astream(cached_messages, **call_kwargs):
                    accumulated = chunk if accumulated is None else accumulated + chunk
                    text = chunk.text
                    if text:
                        if not emitted:
                            ttft_ms = (time.monotonic() - start) * 1000
                        emitted = True
                        yield StreamChunk(text=text)
            except Exception as exc:  # noqa: BLE001
                await breaker.record_failure()
                self._tracer.on_attempt(
                    CallEvent(
                        model_id,
                        provider,
                        "failure",
                        latency_ms=(time.monotonic() - start) * 1000,
                        ttft_ms=ttft_ms,
                        error=f"{type(exc).__name__}: {exc}",
                        input=trace_input,
                        output=result_text(accumulated) if accumulated else None,
                    )
                )
                if emitted:
                    self._tracer.on_call_end(succeeded=False, attempts=len(attempts) + 1)
                    raise
                attempts[model_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Stream from %s failed pre-token, falling back: %s", model_id, exc)
                continue

            await breaker.record_success()
            logger.info("AI stream succeeded: model=%s", model_id)
            # Provider `astream` usage_metadata is unreliable (see docstring),
            # so a streamed call's usage falls back to the same character
            # estimate `candidate_models` filters chains by, rather than
            # leaving it unavailable to `LastCallUsage` callers entirely.
            stream_input_tokens, stream_output_tokens = (
                usage_from_result(accumulated) if accumulated else (None, None)
            )
            if stream_input_tokens is None:
                stream_input_tokens = estimate_tokens(chars)
            if stream_output_tokens is None:
                output_text = result_text(accumulated) if accumulated else None
                stream_output_tokens = estimate_tokens(len(output_text)) if output_text else 0
            _LAST_CALL_USAGE.set(LastCallUsage(model_id, stream_input_tokens, stream_output_tokens))
            self._tracer.on_attempt(
                CallEvent(
                    model_id,
                    provider,
                    "success",
                    latency_ms=(time.monotonic() - start) * 1000,
                    ttft_ms=ttft_ms,
                    input=trace_input,
                    output=result_text(accumulated) if accumulated else None,
                )
            )
            self._tracer.on_call_end(succeeded=True, attempts=len(attempts) + 1)
            # One trailing marker with the end-of-stream facts the deltas
            # can't carry: whether the provider truncated at the output cap
            # (always), and the resolved tool calls (only when `tools` was
            # passed — `None` otherwise, preserving the pre-tools contract).
            yield StreamChunk(
                tool_calls=(accumulated.tool_calls if accumulated else []) if tools else None,
                truncated=was_truncated(accumulated) if accumulated else False,
            )
            return

        self._tracer.on_call_end(succeeded=False, attempts=len(attempts))
        raise AllProvidersFailedError(attempts)

    def breaker_states(self) -> dict[str, str]:
        """Model id -> circuit state, for health/observability endpoints.

        Keyed per model (not per provider) so one model's failures — e.g. a
        structured-output parsing failure specific to that model's quirks —
        can't trip the breaker for sibling models from the same provider that
        would otherwise still succeed.
        """
        return {name: breaker.state.value for name, breaker in self._breakers.items()}

    async def breaker_details(self, model_ids: Sequence[str] | None = None) -> list[BreakerDetail]:
        """Per-model breaker detail (state, failure_count, opened_at,
        recovery_seconds) for the `/admin` AI Gateway panel — `breaker_states`
        stays the minimal shape `/health` already relies on.

        `model_ids` (e.g. `ai_gateway.settings.known_model_ids()`), when
        given, ensures every id has a `CircuitBreaker` — one hasn't been
        constructed until a model's first call (`_breaker`) — and refreshes
        it from the persistent store (`CircuitBreaker.refresh`), so a model
        that only ever tripped in another replica or the eval worker still
        shows its real state here instead of defaulting to CLOSED."""
        for model_id in model_ids or ():
            await self._breaker(model_id).refresh()
        details = {
            name: BreakerDetail(
                model_id=name,
                state=breaker.state.value,
                failure_count=breaker.failure_count,
                window_calls=breaker.window_calls,
                failure_rate=breaker.failure_rate,
                opened_at=breaker.opened_at or None,
                recovery_seconds=breaker.recovery_seconds,
                retry_after_seconds=(
                    max(0.0, breaker.recovery_seconds - (time.time() - breaker.opened_at))
                    if breaker.state is CircuitState.OPEN
                    else None
                ),
            )
            for name, breaker in self._breakers.items()
        }
        return sorted(details.values(), key=lambda d: d.model_id)

    async def reset_breaker(self, model_id: str) -> bool:
        """Force a tripped breaker CLOSED again (admin action). Returns False
        if this process has never seen a call for `model_id` — nothing to
        reset."""
        breaker = self._breakers.get(model_id)
        if breaker is None:
            return False
        await breaker.force_close()
        return True

    # -- internals -----------------------------------------------------------

    def _breaker(self, model_id: str) -> CircuitBreaker:
        if model_id not in self._breakers:
            self._breakers[model_id] = CircuitBreaker(
                name=model_id,
                failure_rate_threshold=self._settings.circuit_failure_rate_threshold,
                min_window_calls=self._settings.circuit_min_window_calls,
                window_size=self._settings.circuit_window_size,
                window_seconds=self._settings.circuit_window_seconds,
                recovery_seconds=self._settings.circuit_recovery_seconds,
                half_open_max_calls=self._settings.circuit_half_open_max_calls,
                store=self._circuit_breaker_store,
            )
        return self._breakers[model_id]

    def _client(
        self,
        model_id: str,
        temperature: float,
        *,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
        max_tokens: int | None = None,
    ) -> BaseChatModel:
        cache_key = (model_id, temperature, thinking, thinking_budget_tokens, max_tokens)
        if cache_key not in self._clients:
            self._clients[cache_key] = build_chat_model(
                self._settings,
                model_id,
                temperature,
                thinking=thinking,
                thinking_budget_tokens=thinking_budget_tokens,
                max_tokens=max_tokens,
            )
        return self._clients[cache_key]

    async def _invoke_with_retry(
        self,
        model_id: str,
        messages: Sequence[BaseMessage] | str,
        temperature: float,
        schema: type[BaseModel] | None,
        tools: Sequence[Any] | None,
        tool_choice: str | None,
        invoke_kwargs: dict[str, Any],
        *,
        thinking: bool = False,
        thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
        max_tokens: int | None = None,
    ) -> tuple[AIMessage | BaseModel, dict[str, Any] | None]:
        """Returns (result, raw_usage_metadata). `raw_usage_metadata` is only
        ever populated for a `schema` call: LangChain's `with_structured_output`
        normally discards the underlying `AIMessage` (and its `usage_metadata`)
        once it parses the schema out, leaving `chat()` nothing to read cost
        off (see `usage_from_result`'s docstring). Requesting `include_raw`
        keeps that `AIMessage` around instead — its `usage_metadata` is
        surfaced here so `chat()` can still cost/count a structured-output
        call the same way it does a plain-text one. Plain/tool calls return
        `raw_usage_metadata=None`; `usage_from_result(result)` already covers
        those directly."""
        client: Any = self._client(
            model_id,
            temperature,
            thinking=thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            max_tokens=max_tokens,
        )
        provider, _ = parse_model_id(model_id)
        provider_enum = parse_provider(provider)
        if tools:
            client = client.bind_tools(
                tools, **({"tool_choice": tool_choice} if tool_choice else {})
            )
        if schema is not None:
            method = structured_output_method(provider_enum)
            client = client.with_structured_output(
                schema, include_raw=True, **({"method": method} if method else {})
            )

        cached_messages = apply_prompt_caching(wrap_tool_outputs(messages), provider_enum)
        call_kwargs = _with_gateway_provider_metadata(invoke_kwargs, provider)

        last_exc: Exception | None = None
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                raw_result = await client.ainvoke(cached_messages, **call_kwargs)
                if schema is not None:
                    # `include_raw=True` wraps the result as
                    # {"raw": AIMessage, "parsed": schema|None, "parsing_error": ...}
                    # and — unlike the non-include_raw mode — doesn't raise on
                    # a parse failure, so the isinstance check below still has
                    # to catch that case itself.
                    parsed = raw_result.get("parsed") if isinstance(raw_result, dict) else None
                    if not isinstance(parsed, schema):
                        # Some providers' structured-output modes (e.g. Ollama's
                        # forced "function_calling") can return None or a
                        # malformed shape without raising when the model replies
                        # without a tool call. Treat that as a failed attempt so
                        # the retry/fallback loop below — and chat()'s model
                        # fallback — kick in instead of a bad result silently
                        # propagating as a "success".
                        raise TypeError(
                            f"Structured output call to {model_id} returned "
                            f"{type(parsed).__name__}, expected {schema.__name__}"
                        )
                    raw_message = raw_result.get("raw")
                    usage = getattr(raw_message, "usage_metadata", None)
                    return parsed, (usage or None)
                return raw_result, None
            except Exception as exc:  # noqa: BLE001 — classified below
                last_exc = exc
                if not is_transient(exc) or attempt == self._settings.llm_max_retries:
                    raise
                delay = exponential_backoff_delay(self._settings.llm_retry_base_seconds, attempt)
                logger.info(
                    "Transient error from %s (attempt %d), retrying in %.1fs: %s",
                    model_id,
                    attempt + 1,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)
        raise last_exc  # pragma: no cover — unreachable, loop always returns/raises


@lru_cache
def get_gateway() -> AIGateway:
    # The app-wide singleton gets the real logging exporter plus an OTel
    # span exporter (keyless no-op unless OTEL_TRACING_ENABLED is set —
    # observability.otel.configure() registers the global
    # TracerProvider at startup; see ADR 0008) fanned out via
    # CompositeTracer, and, when REDIS_URL is configured, a real cache
    # backend and circuit-breaker store (storages.redis, the one deliberate
    # exception to ai_gateway otherwise not depending on storages — see
    # storages.interface.ChatCacheStore/CircuitBreakerStore); `AIGateway()`
    # constructed directly (tests, ad hoc scripts) still defaults to
    # `NullTracer` and no cache/store (None), so nothing outside the app's
    # own gateway logs, spans, or persists breaker state anywhere.
    return AIGateway(
        cache=get_chat_cache_store(),
        tracer=CompositeTracer([LoggingTracer(), OtelTracer()]),
        circuit_breaker_store=get_circuit_breaker_store(),
    )
