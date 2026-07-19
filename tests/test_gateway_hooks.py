"""Tests for the gateway's cache and tracer hooks."""

import json
import logging

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ai_gateway.cache import SemanticCache
from ai_gateway.gateway import get_gateway
from ai_gateway.models import Model
from ai_gateway.providers import Provider
from ai_gateway.tracing import CompositeTracer, LoggingTracer, NullTracer, OtelTracer

from tests.test_gateway import FakeClient, make_gateway


class _DummySchema(BaseModel):
    answer: str


class RecordingCircuitBreakerStore:
    def __init__(self):
        self._data: dict[str, dict] = {}

    async def get(self, name):
        return self._data.get(name)

    async def set(self, name, snapshot):
        self._data[name] = dict(snapshot)


class RecordingCache:
    def __init__(self, hit: AIMessage | None = None):
        self.hit = hit
        self.get_calls = 0
        self.set_calls = []

    async def get(self, messages, *, model_chain, temperature, schema=None):
        self.get_calls += 1
        return self.hit

    async def set(self, messages, reply, *, model_chain, temperature, schema=None):
        self.set_calls.append(reply)


class RecordingTracer:
    def __init__(self):
        self.events = []
        self.attempt_events = []

    def on_call_start(self, model_chain, *, prompt_chars=None, model_chain_name=None):
        self.events.append(("start", list(model_chain)))
        self.start_prompt_chars = prompt_chars
        self.start_model_chain_name = model_chain_name

    def on_attempt(self, event):
        self.events.append((event.outcome, event.model_id))
        self.attempt_events.append(event)

    def on_call_end(self, *, succeeded, attempts):
        self.events.append(("end", succeeded, attempts))

    def on_cache_hit(self, model_chain, *, input=None, output=None, model_chain_name=None):
        self.events.append(("cache_hit", list(model_chain)))
        self.cache_hit_input = input
        self.cache_hit_output = output
        self.cache_hit_model_chain_name = model_chain_name


async def test_cache_hit_skips_model_call():
    client = FakeClient(reply="fresh")
    gateway = make_gateway({"openai:gpt-4o-mini": client})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))

    result = await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "cached"
    assert client.calls == 0


async def test_cache_hit_reports_on_cache_hit_only():
    tracer = RecordingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))
    gateway._tracer = tracer

    await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])

    # No start/attempt/end events — a cache hit never reaches the fallback
    # loop, so on_cache_hit is the only signal a hit occurred.
    assert tracer.events == [("cache_hit", ["openai:gpt-4o-mini"])]


async def test_cache_hit_tags_the_resolved_chain_name():
    # `model_chain_name` lets /admin tell apart a cache hit from a router/
    # summary call (light/standard/router/...) versus the final chat reply
    # (never cacheable — see AIGateway.chat's `cacheable` check) instead of
    # every cache_hit event looking identical.
    from ai_gateway.model_tier import ModelChainName

    tracer = RecordingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))
    gateway._tracer = tracer

    await gateway.chat("2+2", model_chain=None)

    assert tracer.cache_hit_model_chain_name == ModelChainName.DEFAULT


async def test_cache_populated_on_success():
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    result = await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "fresh"
    assert cache.get_calls == 1
    assert [r.content for r in cache.set_calls] == ["fresh"]


async def test_schema_calls_are_cacheable():
    # Structured (schema) calls used to be excluded from caching, but every
    # BaseModule.run() call passes a schema — excluding them meant solution/
    # hint calls, the best candidate for repeated exact questions, never hit
    # the cache. schema is part of the key (see RecordingCache.get/set).
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"], schema=_DummySchema)

    assert cache.get_calls == 1
    assert len(cache.set_calls) == 1


async def test_tool_calls_are_not_cached():
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"], tools=["fake_tool"])

    assert cache.get_calls == 0
    assert cache.set_calls == []


async def test_short_number_less_query_is_not_cached():
    # "hi"/"thanks"/"explain" carry too little content to safely key a
    # reply cache on — see pkg.utils.is_meaningful_query. Judged on the
    # latest human message, not the (always-long) full prompt.
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    assert cache.get_calls == 0
    assert cache.set_calls == []


async def test_short_numeric_query_is_still_cached():
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])

    assert cache.get_calls == 1
    assert len(cache.set_calls) == 1


async def test_long_number_less_query_is_still_cached():
    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat("what is photosynthesis in plants", model_chain=["openai:gpt-4o-mini"])

    assert cache.get_calls == 1
    assert len(cache.set_calls) == 1


async def test_cacheability_is_judged_on_the_latest_human_message_not_the_full_prompt():
    # A system prompt ahead of the human turn is always long enough to pass
    # a naive full-prompt length check — the gate must key on the human
    # turn's own text (`latest_human_text`), not `prompt_chars`.
    from langchain_core.messages import HumanMessage, SystemMessage

    cache = RecordingCache()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = cache

    await gateway.chat(
        [
            SystemMessage(content="You are a tutor. " * 10),
            HumanMessage(content="hi"),
        ],
        model_chain=["openai:gpt-4o-mini"],
    )

    assert cache.get_calls == 0
    assert cache.set_calls == []


class RaisingCache:
    """Simulates a cache backend (e.g. Redis) that's unreachable — `get`/
    `set` should never take the whole call down with them."""

    async def get(self, messages, *, model_chain, temperature, schema=None):
        raise ConnectionError("cache backend unreachable")

    async def set(self, messages, reply, *, model_chain, temperature, schema=None):
        raise ConnectionError("cache backend unreachable")


async def test_cache_get_failure_falls_through_to_model_call():
    client = FakeClient(reply="fresh")
    gateway = make_gateway({"openai:gpt-4o-mini": client})
    gateway._cache = RaisingCache()

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    assert result.content == "fresh"
    assert client.calls == 1


async def test_cache_set_failure_does_not_fail_the_call():
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RaisingCache()

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    assert result.content == "fresh"


async def test_tracer_records_failure_then_success():
    tracer = RecordingTracer()
    gateway = make_gateway(
        {
            "openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("permanent")),
            "anthropic:claude-haiku-4-5": FakeClient(reply="fallback"),
        }
    )
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"])
    outcomes = [e[0] for e in tracer.events]
    assert outcomes == ["start", "failure", "success", "end"]
    assert tracer.events[-1] == ("end", True, 2)


async def test_chat_success_records_token_usage_and_cost():
    tracer = RecordingTracer()
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "total_tokens": 2_000_000}
    model_id = Provider.OPENAI.model_id(Model.GPT_4O_MINI)
    gateway = make_gateway({model_id: FakeClient(reply="hi", usage_metadata=usage)})
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=[model_id])

    event = tracer.attempt_events[-1]
    assert event.input_tokens == 1_000_000
    assert event.output_tokens == 1_000_000
    # GPT_4O_MINI pricing: $0.15/$0.60 per million input/output tokens.
    assert event.cost_usd == pytest.approx(0.75)


async def test_chat_without_usage_metadata_leaves_tokens_and_cost_none():
    tracer = RecordingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="hi")})
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    event = tracer.attempt_events[-1]
    assert event.input_tokens is None
    assert event.output_tokens is None
    assert event.cost_usd is None


async def test_chat_records_prompt_chars_on_call_start():
    tracer = RecordingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="hi")})
    gateway._tracer = tracer

    await gateway.chat("hello there", model_chain=["openai:gpt-4o-mini"])

    assert tracer.start_prompt_chars == len("hello there")


async def test_stream_records_ttft_and_latency():
    tracer = RecordingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(stream_chunks=["hel", "lo"])})
    gateway._tracer = tracer

    chunks = [chunk async for chunk in gateway.stream("hi", model_chain=["openai:gpt-4o-mini"])]

    assert [c.text for c in chunks if c.text] == ["hel", "lo"]
    outcomes = [e[0] for e in tracer.events]
    assert outcomes == ["start", "success", "end"]
    event = tracer.attempt_events[-1]
    assert event.ttft_ms is not None
    assert event.latency_ms is not None
    assert event.ttft_ms <= event.latency_ms
    # Streaming doesn't reliably surface usage_metadata across providers.
    assert event.input_tokens is None
    assert event.cost_usd is None


async def test_stream_falls_back_before_first_token():
    tracer = RecordingTracer()
    gateway = make_gateway(
        {
            "openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("down")),
            "anthropic:claude-haiku-4-5": FakeClient(stream_chunks=["ok"]),
        }
    )
    gateway._tracer = tracer

    chunks = [
        chunk
        async for chunk in gateway.stream(
            "hi", model_chain=["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"]
        )
    ]

    assert [c.text for c in chunks if c.text] == ["ok"]
    outcomes = [e[0] for e in tracer.events]
    assert outcomes == ["start", "failure", "success", "end"]


async def test_default_stubs_are_behavior_neutral():
    # No cache (None) and a backend-less SemanticCache both always miss;
    # NullTracer is a no-op — a gateway wired with them behaves identically.
    for cache in (None, SemanticCache()):
        gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
        gateway._cache = cache
        gateway._tracer = NullTracer()
        result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
        assert result.content == "ok"


async def test_get_gateway_wires_logging_tracer():
    get_gateway.cache_clear()
    try:
        tracer = get_gateway()._tracer
        assert isinstance(tracer, CompositeTracer)
        assert any(isinstance(t, LoggingTracer) for t in tracer._tracers)
        assert any(isinstance(t, OtelTracer) for t in tracer._tracers)
    finally:
        get_gateway.cache_clear()


async def test_circuit_breaker_state_persists_across_gateway_instances():
    # Two AIGateway instances sharing a circuit_breaker_store simulate a
    # process restart: the breaker that trips in the first is already OPEN
    # in the second, instead of every restart starting every model CLOSED.
    store = RecordingCircuitBreakerStore()
    model_id = "openai:gpt-4o-mini"
    gateway_a = make_gateway({model_id: FakeClient(failures=99, exc=ValueError("down"))})
    gateway_a._circuit_breaker_store = store

    for _ in range(gateway_a._settings.circuit_min_window_calls):
        with pytest.raises(Exception):
            await gateway_a.chat("hi", model_chain=[model_id])
    assert gateway_a.breaker_states()[model_id] == "open"

    gateway_b = make_gateway({model_id: FakeClient(reply="should not be reached")})
    gateway_b._circuit_breaker_store = store
    with pytest.raises(Exception):
        await gateway_b.chat("hi", model_chain=[model_id])
    assert gateway_b.breaker_states()[model_id] == "open"


async def test_logging_tracer_emits_structured_events(caplog):
    tracer = LoggingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
    gateway._tracer = tracer

    with caplog.at_level(logging.INFO, logger="ai_gateway.tracing"):
        await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "ai_gateway.tracing"
    ]
    assert [e["event"] for e in events] == ["call_start", "attempt", "call_end"]
    assert events[0]["prompt_chars"] == len("hi")
    attempt = events[1]
    assert attempt["model_id"] == "openai:gpt-4o-mini"
    assert attempt["outcome"] == "success"
    # Full prompt/reply text lives on the OTel span, never in plaintext logs.
    assert "input" not in attempt
    assert "output" not in attempt


async def test_logging_tracer_emits_cache_hit_event(caplog):
    tracer = LoggingTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))
    gateway._tracer = tracer

    with caplog.at_level(logging.INFO, logger="ai_gateway.tracing"):
        await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])

    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "ai_gateway.tracing"
    ]
    assert [e["event"] for e in events] == ["cache_hit"]
    assert events[0]["model_chain"] == ["openai:gpt-4o-mini"]
    assert "model_chain_name" in events[0]


async def test_logging_tracer_redacts_pii_from_error(caplog):
    tracer = LoggingTracer()
    gateway = make_gateway(
        {"openai:gpt-4o-mini": FakeClient(failures=99, exc=ValueError("contact a@x.com"))},
        circuit_min_window_calls=99,
    )
    gateway._tracer = tracer

    with caplog.at_level(logging.WARNING, logger="ai_gateway.tracing"):
        with pytest.raises(Exception):
            await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "ai_gateway.tracing"
    ]
    attempt = next(e for e in events if e["event"] == "attempt")
    assert "a@x.com" not in attempt["error"]
    assert "<EMAIL_1>" in attempt["error"]


def _in_memory_tracer():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


async def test_otel_tracer_is_a_no_op_without_a_configured_provider():
    # OtelTracer() with no injected tracer falls back to the OTel API's
    # ambient default — a no-op when no TracerProvider is registered
    # globally, same keyless-is-free contract LangfuseCostTracer held.
    tracer = OtelTracer()
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
    gateway._tracer = tracer

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])
    assert result.content == "ok"


async def test_otel_tracer_emits_model_attempt_span_with_cost():
    otel_tracer, exporter = _in_memory_tracer()
    tracer = OtelTracer(tracer=otel_tracer)
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "total_tokens": 2_000_000}
    model_id = Provider.OPENAI.model_id(Model.GPT_4O_MINI)
    gateway = make_gateway({model_id: FakeClient(reply="hi", usage_metadata=usage)})
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=[model_id])

    spans = exporter.get_finished_spans()
    # One `gateway_call` span bounding the fallback-chain attempt sequence,
    # plus one `model_attempt` span nested under it for this call's single
    # candidate.
    assert {s.name for s in spans} == {"gateway_call", "model_attempt"}
    span = next(s for s in spans if s.name == "model_attempt")
    assert span.attributes["model_id"] == model_id
    assert span.attributes["outcome"] == "success"
    # GPT_4O_MINI pricing: $0.15/$0.60 per million input/output tokens.
    assert span.attributes["cost_usd"] == pytest.approx(0.75)
    call_span = next(s for s in spans if s.name == "gateway_call")
    assert call_span.attributes["outcome"] == "success"
    assert call_span.attributes["attempts"] == 1


async def test_otel_tracer_model_attempt_span_carries_input_and_output():
    # Regression coverage: a `model_attempt` span must show the exact
    # prompt an attempt saw (system prompt included, not just the flow-level
    # summary `observability.otel.update_current_observation` captures) and
    # the parsed reply — the "missing system prompt"/"no input, output"
    # trace gaps.
    otel_tracer, exporter = _in_memory_tracer()
    tracer = OtelTracer(tracer=otel_tracer)
    model_id = Provider.OPENAI.model_id(Model.GPT_4O_MINI)
    gateway = make_gateway({model_id: FakeClient(reply="It's 4.")})
    gateway._tracer = tracer

    from langchain_core.messages import HumanMessage, SystemMessage

    await gateway.chat(
        [SystemMessage(content="You are a tutor."), HumanMessage(content="What is 2+2?")],
        model_chain=[model_id],
    )

    span = next(s for s in exporter.get_finished_spans() if s.name == "model_attempt")
    assert "You are a tutor." in span.attributes["input"]
    assert "What is 2+2?" in span.attributes["input"]
    assert span.attributes["output"] == "It's 4."


async def test_otel_tracer_omits_cost_attribute_when_cost_is_none():
    otel_tracer, exporter = _in_memory_tracer()
    tracer = OtelTracer(tracer=otel_tracer)
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="hi")})
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    spans = exporter.get_finished_spans()
    span = next(s for s in spans if s.name == "model_attempt")
    assert "cost_usd" not in span.attributes


async def test_otel_tracer_emits_cache_hit_span():
    otel_tracer, exporter = _in_memory_tracer()
    tracer = OtelTracer(tracer=otel_tracer)
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))
    gateway._tracer = tracer

    await gateway.chat("2+2", model_chain=["openai:gpt-4o-mini"])

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "cache_hit"
    # A cache hit skips the model call entirely — without `input`/`output`
    # on the span, "what got served from cache" is invisible in the trace.
    assert spans[0].attributes["input"] == "2+2"
    assert spans[0].attributes["output"] == "cached"


async def test_otel_tracer_cache_hit_span_carries_resolved_chain_name():
    # Distinguishes a router/summary cache hit from a hint/solution one in
    # the /admin waterfall instead of every cache_hit span looking the same.
    otel_tracer, exporter = _in_memory_tracer()
    tracer = OtelTracer(tracer=otel_tracer)
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
    gateway._cache = RecordingCache(hit=AIMessage(content="cached"))
    gateway._tracer = tracer

    await gateway.chat("2+2", model_chain=None)

    span = exporter.get_finished_spans()[0]
    assert span.attributes["model_chain_name"] == "default"


async def test_otel_tracer_failure_is_swallowed(monkeypatch):
    class BoomTracer:
        def start_span(self, *args, **kwargs):
            raise RuntimeError("otel down")

    tracer = OtelTracer(tracer=BoomTracer())
    usage = {"input_tokens": 100, "output_tokens": 100, "total_tokens": 200}
    model_id = Provider.OPENAI.model_id(Model.GPT_4O_MINI)
    gateway = make_gateway({model_id: FakeClient(reply="hi", usage_metadata=usage)})
    gateway._tracer = tracer

    result = await gateway.chat("hi", model_chain=[model_id])
    assert result.content == "hi"


async def test_composite_tracer_fans_out_to_all_sub_tracers():
    a, b = RecordingTracer(), RecordingTracer()
    tracer = CompositeTracer([a, b])
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
    gateway._tracer = tracer

    await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    assert [e[0] for e in a.events] == ["start", "success", "end"]
    assert [e[0] for e in b.events] == ["start", "success", "end"]


async def test_composite_tracer_isolates_a_failing_sub_tracer():
    class BrokenTracer:
        def on_call_start(self, *a, **k):
            raise RuntimeError("boom")

        def on_attempt(self, *a, **k):
            raise RuntimeError("boom")

        def on_call_end(self, *a, **k):
            raise RuntimeError("boom")

        def on_cache_hit(self, *a, **k):
            raise RuntimeError("boom")

    healthy = RecordingTracer()
    tracer = CompositeTracer([BrokenTracer(), healthy])
    gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="ok")})
    gateway._tracer = tracer

    result = await gateway.chat("hi", model_chain=["openai:gpt-4o-mini"])

    assert result.content == "ok"
    assert [e[0] for e in healthy.events] == ["start", "success", "end"]
