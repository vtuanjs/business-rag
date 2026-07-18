"""Tests for `observability.otel` — the OTel observability seam (ADR 0008,
refocused by ADR 0021).

Two sinks, tested against two fixtures:

- **This app's Postgres** keeps only what has to be complete — `llm_usage`
  (one row per model attempt) and `trace_scores`. Written through
  `PostgresTraceStore` on the in-memory SQLite fixture, same as
  `test_trace_store.py`. `@observe` business spans and the full waterfall are
  *not* here any more.
- **Jaeger** (OTLP) gets the full span tree. `in_memory_spans` installs an
  `InMemorySpanExporter` alongside the real processors so the span
  names/kinds/attributes/parent-linkage that used to be asserted against
  Postgres can still be asserted — against the sink they actually go to now.

No real Postgres/network in either case.
"""

import asyncio
from contextlib import asynccontextmanager

import opentelemetry.trace as otel_trace_api
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool as lc_tool
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

from agents.context import RagContext
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from evals.runner import EvalCase, run_golden_set
from observability import otel
from observability.settings import DEFAULT_OTEL_SAMPLE_RATE
from storages.postgres.models import SpanKind, TraceSession, TraceSessionKind
from storages.postgres.store import PostgresSessionStore, PostgresTraceStore


@lc_tool("query_business_data")
async def _fake_query_business_data(view_name: str, filters: dict | None = None) -> str:
    """Test double for query_business_data — no real DB access."""
    return f"42 rows for {view_name}"


def tool_call_message(name="query_business_data", args=None, call_id="call_1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {"view_name": "orders"}, "id": call_id}],
    )


class _StreamChunk:
    def __init__(self, text=None, tool_calls=None):
        self.text = text
        self.tool_calls = tool_calls


class ScriptedGateway:
    """Returns scripted replies in order; records each call's kwargs."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def stream(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply.content:
            yield _StreamChunk(text=reply.content)
        yield _StreamChunk(tool_calls=getattr(reply, "tool_calls", None) or [])


async def _drain_background_writes(before: set):
    """`otel._run_best_effort` schedules usage/score writes as fire-and-forget
    tasks (`on_end` can't be awaited) — this awaits whatever new tasks
    appeared since `before` (a snapshot of `asyncio.all_tasks()`), so a test
    can deterministically wait for them to land instead of racing a fixed
    `asyncio.sleep`."""
    new_tasks = asyncio.all_tasks() - before - {asyncio.current_task()}
    if new_tasks:
        await asyncio.gather(*new_tasks)


def _reset_global_tracer_provider() -> None:
    """`otel.configure()` registers its provider as OTel's process-global one
    (`trace.set_tracer_provider`) so `ai_gateway.tracing.OtelTracer`'s default
    `get_tracer()` can find it — but the OTel SDK only honors the *first*
    `set_tracer_provider` call per process. Reset the SDK's own globals
    between tests, or only the first test to call `configure()` would ever
    register."""
    otel_trace_api._TRACER_PROVIDER = None
    otel_trace_api._TRACER_PROVIDER_SET_ONCE = Once()


@pytest.fixture(autouse=True)
def _reset_otel_state():
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None
    _reset_global_tracer_provider()
    yield
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None
    _reset_global_tracer_provider()


@pytest.fixture
def sqlite_trace_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresTraceStore(session)

    return _factory


@pytest.fixture
def sqlite_session_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresSessionStore(session)

    return _factory


@pytest.fixture
async def session_row(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresSessionStore(session)
        return await store.create(TraceSession(kind=TraceSessionKind.CHAT))


@pytest.fixture
def in_memory_spans():
    """Capture the full span tree the OTLP/Jaeger export would receive.

    Since ADR 0021 the span waterfall is not in Postgres — but it's still
    built, and still what an operator debugs from in Jaeger. Installing an
    `InMemorySpanExporter` as an extra processor (`configure()` must have run
    first) lets a test assert the same span names/kinds/attributes/parent
    linkage that used to be asserted against `trace_spans`."""
    exporter = InMemorySpanExporter()

    def _attach() -> InMemorySpanExporter:
        otel._provider.add_span_processor(SimpleSpanProcessor(exporter))
        return exporter

    return _attach


@pytest.fixture
async def file_sqlite_session_factory(tmp_path):
    """A file-backed SQLite engine — the session-assembly tests have a
    foreground reader and a fire-and-forget background writer
    (`otel._run_best_effort`) genuinely concurrently open sessions against the
    same database, which `StaticPool` (`conftest.sqlite_engine`, one shared
    connection) isn't safe for. A file-backed DB gives each session its own
    connection, serialized by SQLite's own file locking."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'otel_test.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def file_trace_store_factory(file_sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with file_sqlite_session_factory() as session:
            yield PostgresTraceStore(session)

    return _factory


@pytest.fixture
def file_session_store_factory(file_sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with file_sqlite_session_factory() as session:
            yield PostgresSessionStore(session)

    return _factory


class TestDisabledIsNoop:
    async def test_observe_still_calls_function_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)

        @otel.observe()
        def add(a, b):
            return a + b

        assert add(1, 2) == 3
        assert otel._provider is None

    async def test_async_observe_still_calls_function_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)

        @otel.observe()
        async def add(a, b):
            return a + b

        assert await add(1, 2) == 3

    def test_score_current_trace_is_noop_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        token = otel.set_current_session("some-session")
        try:
            otel.score_current_trace(name="cost_usd", value=0.01)  # must not raise
        finally:
            otel.reset_current_session(token)

    def test_trace_callbacks_empty_without_tracing(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        assert otel.trace_callbacks() == []


class TestSpanProcessorWiring:
    """`configure()` always installs `UsageSpanProcessor`; the OTLP/Jaeger
    export is additive, gated on `OTEL_EXPORTER_OTLP_ENDPOINT`
    (`_add_otlp_span_processor`)."""

    @pytest.fixture(autouse=True)
    def _no_hatchet_instrumentation(self, monkeypatch):
        """`configure()` also calls `_instrument_hatchet`, which adds a
        `HatchetInstrumentor` span processor whenever `has_real_token()` is
        true — and that reads `HATCHET_CLIENT_TOKEN` from the `.env` *file*, so
        a dev with a real token would see an extra processor these count
        assertions don't expect. Neutralize it so this class tests only the
        OTLP wiring, matching the keyless CI environment."""
        monkeypatch.setattr(otel, "_instrument_hatchet", lambda provider: None)

    def test_no_otlp_processor_when_endpoint_unset(self, monkeypatch, sqlite_trace_store_factory):
        monkeypatch.delenv(otel._OTLP_ENDPOINT_ENV, raising=False)
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        processors = otel._provider._active_span_processor._span_processors
        assert len(processors) == 1
        assert isinstance(processors[0], otel.UsageSpanProcessor)

    def test_adds_otlp_processor_when_endpoint_set(self, monkeypatch, sqlite_trace_store_factory):
        monkeypatch.setenv(otel._OTLP_ENDPOINT_ENV, "http://localhost:4318")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        processors = otel._provider._active_span_processor._span_processors
        assert len(processors) == 2
        assert isinstance(processors[0], otel.UsageSpanProcessor)
        # The OTLP export is wrapped in the per-trace sampling filter, so usage
        # stays 100% while Jaeger only gets a fraction (ADR 0021).
        assert isinstance(processors[1], otel._TraceSampledProcessor)

    @pytest.mark.parametrize(
        "raw,expected",
        [
            # A bare base URL gains the signal path (Jaeger 404s a POST to `/`).
            ("http://localhost:4318", "http://localhost:4318/v1/traces"),
            ("http://localhost:4318/", "http://localhost:4318/v1/traces"),
            # Already-correct paths pass through (no double-append).
            ("http://localhost:4318/v1/traces", "http://localhost:4318/v1/traces"),
            ("http://localhost:4318/v1/traces/", "http://localhost:4318/v1/traces"),
            # An explicit non-default path (e.g. a collector behind a prefix) is
            # the caller's intent — left untouched.
            ("http://gw/otel", "http://gw/otel"),
        ],
    )
    def test_normalize_otlp_endpoint(self, raw, expected):
        assert otel._normalize_otlp_endpoint(raw) == expected


class TestUsageAndScoresWritten:
    """What the app DB keeps: `llm_usage` for model attempts, `trace_scores`
    for everything `score_current_trace` emits. `@observe` business spans are
    deliberately *not* written here (ADR 0021) — they go to Jaeger only."""

    async def test_model_attempt_lands_in_llm_usage(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        from ai_gateway.tracing import CallEvent, OtelTracer

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        # Default construction, as get_gateway() uses — resolves the tracer
        # through the global provider configure() registered.
        tracer = OtelTracer()
        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            tracer.on_attempt(
                CallEvent(
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="success",
                    input_tokens=10,
                    output_tokens=5,
                    cost_usd=0.001,
                )
            )
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            agg = await store.aggregate_for_sessions([session_row.id])
            scores = await store.scores_for_session(session_row.id)

        assert agg[session_row.id]["call_count"] == 1
        assert agg[session_row.id]["total_cost_usd"] == pytest.approx(0.001)
        # The cost score is derived exporter-side from the same attempt.
        assert any(s.name == "cost_usd" and s.value_num == pytest.approx(0.001) for s in scores)

    def test_duration_comes_from_the_latency_attribute(self):
        """`model_attempt` spans are zero-width markers emitted after the call
        returns, so span end-start is 0 — the real timing rides along as the
        `latency_ms` attribute. Reading span arithmetic instead made every
        `llm_usage.duration_ms` land as 0."""

        class _ZeroWidthSpan:
            start_time = 1_000_000_000
            end_time = 1_000_000_000

        row = otel._usage_row(
            _ZeroWidthSpan(), "spanid", "sessionid", {"latency_ms": 1234.5, "outcome": "success"}
        )
        assert row.duration_ms == pytest.approx(1234.5)

    def test_duration_falls_back_to_span_arithmetic(self):
        """Any span kind that does wrap its work — no `latency_ms` attribute —
        still gets measured off the span itself."""

        class _RealSpan:
            start_time = 1_000_000_000
            end_time = 1_500_000_000  # +500ms

        row = otel._usage_row(_RealSpan(), "spanid", "sessionid", {"outcome": "success"})
        assert row.duration_ms == pytest.approx(500.0)

    async def test_observe_business_span_writes_no_usage_row(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:

            @otel.observe(kind=SpanKind.TOOL)
            def do_work():
                return "done"

            assert do_work() == "done"
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            agg = await store.aggregate_for_sessions([session_row.id])
        assert agg == {}  # a TOOL span is not a model attempt — nothing in llm_usage

    async def test_score_current_trace_lands_in_store(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            otel.score_current_trace(name="cost_usd", value=0.05, data_type="NUMERIC")
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            rows = await store.scores_for_session(session_row.id)
        assert len(rows) == 1
        assert rows[0].name == "cost_usd"
        assert rows[0].value_num == pytest.approx(0.05)

    async def test_score_current_trace_without_session_is_noop(
        self, monkeypatch, sqlite_trace_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        otel.score_current_trace(name="cost_usd", value=0.05)  # no session bound, must not raise


class TestEmbeddingFailureIsReported:
    """`ai_gateway.embeddings.embed_text` never raises — a failed embed degrades
    to an empty retrieval channel, which reads as "nothing matched" rather than
    a fault. It reports the failure as an `EMBEDDING_FAILURE` span, which this
    exporter turns into an `embedding_failed` score (the same
    ai_gateway-emits / observability-derives split as `cost_usd`)."""

    async def test_failed_embed_lands_as_score(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        from ai_gateway import embeddings as embeddings_module

        def _boom(settings, model_id):
            raise RuntimeError("tensor a (75) must match tensor b (14)")

        monkeypatch.setattr(embeddings_module, "build_embeddings_model", _boom)
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            result = await embeddings_module.embed_text(
                "q", model_chain=["huggingface_embed:nomic-ai/nomic-embed-text-v1.5"]
            )
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        assert result is None  # still degrades rather than raising

        async with sqlite_trace_store_factory() as store:
            scores = await store.scores_for_session(session_row.id)

        assert len(scores) == 1
        assert scores[0].name == "embedding_failed"
        # CATEGORICAL on the model id, so a dashboard can slice by which model broke.
        assert scores[0].value_str == "huggingface_embed:nomic-ai/nomic-embed-text-v1.5"
        assert "tensor a (75)" in (scores[0].comment or "")

    async def test_successful_embed_emits_no_score(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        # Failures only: an embed runs per query per retrieval channel (and per
        # chunk while ingesting), so scoring successes would swamp the data.
        from ai_gateway import embeddings as embeddings_module

        class _Fake:
            def embed_query(self, text):
                return [0.1, 0.2]

        monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: _Fake())
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            assert await embeddings_module.embed_text("q", model_chain=["huggingface_embed:m"]) == [
                0.1,
                0.2,
            ]
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            scores = await store.scores_for_session(session_row.id)
        assert scores == []


class TestGlobalTracerProviderWiring:
    """`configure()` must register its provider as OTel's process-global one,
    or `ai_gateway.tracing.OtelTracer`'s default `get_tracer()` (a standalone
    package that can't import this module) resolves to the ambient no-op
    provider and silently drops every `model_attempt` span it creates."""

    async def test_configure_registers_the_global_tracer_provider(
        self, monkeypatch, sqlite_trace_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        assert otel_trace_api.get_tracer_provider() is otel._provider


class TestSpanTreeExportedToJaeger:
    """The full span waterfall no longer lives in Postgres (ADR 0021), but it
    is still built and shipped to Jaeger — asserted here against an in-memory
    OTLP sink. This preserves the coverage that used to run against
    `trace_spans`: nested spans link parent→child, and tool-routing metadata
    lands on the right span."""

    async def test_nested_observe_spans_link_parent_to_child(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()

        @otel.observe(name="child", kind=SpanKind.TOOL)
        def child():
            return "done"

        @otel.observe(name="parent")
        def parent():
            return child()

        assert parent() == "done"

        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert "parent" in spans and "child" in spans
        assert spans["child"].parent.span_id == spans["parent"].context.span_id

    async def test_tool_routing_candidates_land_on_the_router_spans(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        from modules.router import RouterOutput
        from tests.test_tool_router import ScriptedGateway as RouterScriptedGateway
        from tests.test_tool_router import _stub_layers
        from tools.router import ToolRouter

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()
        _stub_layers(
            monkeypatch,
            domain_candidates=["business_data"],
            tool_names=["query_business_data"],
        )
        gw = RouterScriptedGateway(
            [RouterOutput(reasoning="r", domain_id="business_data", confidence=0.9)]
        )

        selection = await ToolRouter(gateway=gw).select_tools(query="how many orders?")
        assert selection.domain_matched is True

        spans = {s.name: s for s in exporter.get_finished_spans()}
        # The Layer-1b verdict lands on the classify span, the step that
        # produced it — not on the whole-routing parent.
        assert (
            spans["tool_domain_classify"].attributes["metadata.router_domain_id"] == "business_data"
        )
        assert spans["tool_domain_classify"].attributes["metadata.router_confidence"] == "0.9"
        assert (
            spans["tool_domain_retrieval"].attributes["metadata.domain_candidates"]
            == "['business_data']"
        )
        assert (
            spans["tool_exemplar_retrieval"].attributes["metadata.tool_candidates"]
            == "['query_business_data']"
        )

    async def test_blocked_input_says_which_guardrail_blocked_it(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        """A guardrail block short-circuits the turn with no model call —
        previously indistinguishable in a trace from a turn that just didn't
        need one."""
        from tests.test_guardrails import BlockingGuardrail, make_flow

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()
        monkeypatch.setattr(
            "agents.flows.rag_flow.resolve_guardrails", lambda names: [BlockingGuardrail()]
        )

        flow = make_flow(ScriptedGateway([]), ["blocking"])
        await flow.chat_reply()

        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["input_guardrails"].attributes["metadata.outcome"] == "blocked"
        assert spans["input_guardrails"].attributes["metadata.blocked_by"] == "blocking"

    async def test_cache_lookup_is_spanned_on_hit_and_on_miss(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        """The lookup is a network round-trip on the request path whether or
        not it hits; `cache_hit` only fires on a hit, so without this span a
        slow or failing cache is unexplained latency inside `chat()`."""
        from langchain_core.messages import AIMessage as LcAIMessage

        from tests.test_gateway import FakeClient, make_gateway
        from tests.test_gateway_hooks import RecordingCache

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()

        gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
        gateway._cache = RecordingCache(hit=LcAIMessage(content="cached"))
        await gateway.chat("what is the refund policy?", model_chain=["openai:gpt-4o-mini"])

        hit_spans = {s.name: s for s in exporter.get_finished_spans()}
        assert hit_spans["cache_lookup"].attributes["outcome"] == "hit"
        # A hit never reaches the model, so nothing is written back.
        assert "cache_write" not in hit_spans

        exporter.clear()
        gateway = make_gateway({"openai:gpt-4o-mini": FakeClient(reply="fresh")})
        gateway._cache = RecordingCache(hit=None)
        await gateway.chat("what is the refund policy?", model_chain=["openai:gpt-4o-mini"])

        miss_spans = {s.name: s for s in exporter.get_finished_spans()}
        assert miss_spans["cache_lookup"].attributes["outcome"] == "miss"
        # A miss goes to the model, then writes the reply back — both spanned.
        assert "cache_write" in miss_spans

    async def test_retrieval_channels_each_get_their_own_span(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        """Every retrieval channel is awaited inside its own span, so the
        waterfall shows which one spent the time — they run concurrently, so
        the parent's duration is only the slowest and names none of them."""
        from retrieval.pipeline import retrieve_chunks
        from settings import RagSettings
        from tests.test_retrieval_pipeline import (
            _factory,
            _FakeChunkStore,
            _install,
            _StubReranker,
        )

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()
        _install(monkeypatch, dense_calls=[], graph_calls=[], reranker=_StubReranker())

        await retrieve_chunks(
            "q",
            settings=RagSettings(_env_file=None, graph_retrieval_enabled=True),
            chunk_store_factory=_factory(_FakeChunkStore()),
            entity_store_factory=_factory(object()),
            extra_queries=["alt", "hyde"],
        )

        spans = {s.name: s for s in exporter.get_finished_spans()}
        for name in (
            "retrieval.embed_query",
            "retrieval.dense",
            "retrieval.sparse",
            "retrieval.graph",
            "retrieval.expansion[0]",
            "retrieval.expansion[1]",
            "retrieval.fuse",
            "retrieval.rerank",
        ):
            assert name in spans, f"missing step span {name}"
        assert spans["retrieval.rerank"].attributes["metadata.top_k"] == "5"
        assert spans["retrieval.rerank"].attributes["metadata.reranked"] == "True"

    async def test_router_steps_are_timed_separately_under_their_layer(
        self, monkeypatch, sqlite_trace_store_factory, in_memory_spans
    ):
        """Each routing layer's embed and catalog lookup get their own span, so
        a slow layer can be attributed to one or the other rather than showing
        up as one opaque `tool_domain_retrieval` bar."""
        from modules.router import RouterOutput
        from tests.test_tool_router import ScriptedGateway as RouterScriptedGateway
        from tests.test_tool_router import _stub_layers
        from tools.router import ToolRouter

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        exporter = in_memory_spans()
        _stub_layers(
            monkeypatch,
            domain_candidates=["business_data"],
            tool_names=["query_business_data"],
        )
        gw = RouterScriptedGateway(
            [RouterOutput(reasoning="r", domain_id="business_data", confidence=0.9)]
        )

        await ToolRouter(gateway=gw).select_tools(query="how many orders?")

        spans = {s.name: s for s in exporter.get_finished_spans()}
        for name in (
            "tool_domain_embed",
            "tool_domain_catalog_search",
            "tool_domain_confirm",
            "tool_exemplar_embed",
            "tool_exemplar_catalog_search",
        ):
            assert name in spans, f"missing step span {name}"
        assert (
            spans["tool_domain_embed"].parent.span_id
            == spans["tool_domain_retrieval"].context.span_id
        )
        assert (
            spans["tool_exemplar_embed"].parent.span_id
            == spans["tool_exemplar_retrieval"].context.span_id
        )


class TestSessionAssembly:
    """A live flow run through `open_session` (as `api.chat_task` uses it)
    produces one `trace_sessions` row and its scores. Spans go to Jaeger, not
    the store, so this asserts the session + scores only (ADR 0021)."""

    async def test_chat_flow_run_produces_one_session_with_scores(
        self, monkeypatch, file_trace_store_factory, file_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=file_trace_store_factory,
            session_store_factory=file_session_store_factory,
        )

        gateway = ScriptedGateway([AIMessage(content="Refunds are allowed within 30 days.")])
        state = RagState(messages=[HumanMessage(content="What is our refund policy?")])
        flow = RagFlow(state, RagContext(), gateway=gateway)

        before = asyncio.all_tasks()
        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id is not None
            result = await flow.chat_reply()
        assert result[-1].content == "Refunds are allowed within 30 days."
        await _drain_background_writes(before)

        async with file_trace_store_factory() as store:
            scores = await store.scores_for_session(session_id)
        async with file_session_store_factory() as store:
            session = await store.get(session_id)

        assert session is not None
        assert session.kind == TraceSessionKind.CHAT
        assert session.ended_at is not None
        assert any(sc.name == "prompt_version" for sc in scores)


class TestEvalCaseSessions:
    """Each eval case run opens its own `trace_sessions` row (`kind=EVAL`,
    `user_id=None`) so a failed case can drill down to its trace —
    `evals.runner.run_golden_set`/`_score_case`."""

    async def test_run_golden_set_opens_a_session_per_case(
        self, monkeypatch, file_trace_store_factory, file_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=file_trace_store_factory,
            session_store_factory=file_session_store_factory,
        )

        gateway = ScriptedGateway([AIMessage(content="Refunds are allowed within 30 days.")])
        case = EvalCase(
            id="chat-case",
            question="What is our refund policy?",
            expected_answer="30 days",
            criteria=["answer_correct"],
        )

        before = asyncio.all_tasks()
        results = await run_golden_set(
            [case], gateway=gateway, context=RagContext(), eval_run_id="run-123"
        )
        await _drain_background_writes(before)

        assert len(results) == 1
        session_id = results[0].session_id
        assert session_id is not None

        async with file_session_store_factory() as store:
            session = await store.get(session_id)
        assert session is not None
        assert session.kind == TraceSessionKind.EVAL
        assert session.user_id is None
        assert session.eval_run_id == "run-123"

    async def test_disabled_tracing_leaves_session_id_none(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        gateway = ScriptedGateway([AIMessage(content="Refunds are allowed within 30 days.")])
        case = EvalCase(
            id="chat-case",
            question="What is our refund policy?",
            expected_answer="30 days",
            criteria=["answer_correct"],
        )
        results = await run_golden_set([case], gateway=gateway, context=RagContext())
        assert results[0].session_id is None


class TestOtelSampling:
    """`OTEL_SAMPLE_RATE` gates the OTLP/Jaeger export only (ADR 0021).
    Crucially it does *not* gate session creation any more — `llm_usage` and
    `trace_scores` must be complete, so `open_session` opens a row regardless
    of the sample rate."""

    def test_unset_rate_defaults_to_ten_percent(self, monkeypatch):
        monkeypatch.delenv(otel._SAMPLE_RATE_ENV, raising=False)
        assert otel._otel_sample_rate() == DEFAULT_OTEL_SAMPLE_RATE

    def test_rate_is_clamped_to_valid_range(self, monkeypatch):
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "5")
        assert otel._otel_sample_rate() == 1.0
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "-1")
        assert otel._otel_sample_rate() == 0.0

    def test_unparsable_rate_defaults(self, monkeypatch):
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "not-a-float")
        assert otel._otel_sample_rate() == DEFAULT_OTEL_SAMPLE_RATE

    async def test_session_opens_regardless_of_sample_rate(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "0.0")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )

        # Even at 0% trace export, the session (and so its billing/quality
        # rows) must still be recorded.
        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id is not None


class TestHatchetRunIdAdoption:
    """`open_session` adopts Hatchet's `workflow_run_id` as the session id
    when running inside a task, so one id resolves in Jaeger, the Hatchet
    dashboard, and this database (ADR 0021); a generated id otherwise."""

    async def test_uses_generated_id_outside_a_task(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )
        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id is not None  # a uuid7, not a hatchet run id

    async def test_adopts_the_hatchet_run_id_when_present(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )
        monkeypatch.setattr(otel, "_hatchet_run_id", lambda: "wf-run-abc")
        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id == "wf-run-abc"
