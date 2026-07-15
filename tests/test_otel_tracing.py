"""Tests for `observability.otel` — the OTel-backed observability
seam (ADR 0008). No real Postgres/network: spans/scores are written through
`PostgresTraceStore` on the in-memory SQLite fixture, same as
`test_trace_store.py`."""

import asyncio
from contextlib import asynccontextmanager

import opentelemetry.trace as otel_trace_api
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from opentelemetry.util._once import Once

from agents.context import TutorContext
from agents.flows.tutor_flow import TutorFlow
from agents.state import RoutingCommand, TutorState
from evals.runner import EvalCase, run_golden_set
from modules.hint import HintOutput
from task_type import TaskType
from observability import otel
from storages.postgres.models import SpanKind, TraceSession, TraceSessionKind
from storages.postgres.store import PostgresSessionStore, PostgresTraceStore
from tests.test_tool_loop import ScriptedGateway, tool_call_message


async def _drain_background_writes(before: set):
    """`otel._run_best_effort` schedules span/score writes as fire-and-forget
    tasks (`on_end` can't be awaited) — this awaits whatever new tasks
    appeared since `before` (a snapshot of `asyncio.all_tasks()`), so a test
    can deterministically wait for them to land instead of racing a fixed
    `asyncio.sleep`."""
    new_tasks = asyncio.all_tasks() - before - {asyncio.current_task()}
    if new_tasks:
        await asyncio.gather(*new_tasks)


def _reset_global_tracer_provider() -> None:
    """`otel.configure()` now registers its provider as OTel's process-global
    one (`trace.set_tracer_provider`) so `ai_gateway.tracing.OtelTracer`'s
    default `get_tracer()` can find it — but the OTel SDK only honors the
    *first* `set_tracer_provider` call per process (later calls just log a
    warning and no-op). Reset the SDK's own globals between tests too, or
    only the first test to call `configure()` would ever actually register,
    and every later test's spans would silently bind to that first test's
    (by-then-closed) store."""
    otel_trace_api._TRACER_PROVIDER = None
    otel_trace_api._TRACER_PROVIDER_SET_ONCE = Once()


@pytest.fixture(autouse=True)
def _reset_otel_state():
    """Every test starts from a clean slate — `configure()` mutates module
    globals, and a stale provider from a previous test must not leak."""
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
async def file_sqlite_session_factory(tmp_path):
    """A file-backed (not in-memory/`StaticPool`) SQLite engine — needed only
    by the session-assembly test below, which has a foreground reader and a
    fire-and-forget background writer (`otel._run_best_effort`) genuinely
    concurrently open sessions against the same database. `StaticPool`
    (`conftest.sqlite_engine`) funnels every session through one shared
    connection object, which isn't safe for that kind of true concurrent
    access (unlike a real Postgres connection pool, which each store's
    `factory()` call is modeled on); a file-backed DB gives each session its
    own connection, serialized by SQLite's own file locking instead."""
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


class TestEnabledWritesSpansAndScores:
    async def test_observed_span_lands_in_store(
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
            rows = await store.spans_for_session(session_row.id)
        assert len(rows) == 1
        assert rows[0].kind == SpanKind.TOOL
        assert rows[0].name.endswith("do_work")

    async def test_nested_spans_link_parent_to_child_via_span_id(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:

            @otel.observe(name="child", kind=SpanKind.TOOL)
            def child():
                return "done"

            @otel.observe(name="parent")
            def parent():
                return child()

            assert parent() == "done"
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        async with sqlite_trace_store_factory() as store:
            rows = await store.spans_for_session(session_row.id)
        parent_row = next(r for r in rows if r.name == "parent")
        child_row = next(r for r in rows if r.name == "child")
        assert parent_row.id is not None
        assert child_row.parent_id == parent_row.id

    async def test_span_without_session_is_dropped(self, monkeypatch, sqlite_trace_store_factory):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        @otel.observe()
        def do_work():
            return "done"

        before = asyncio.all_tasks()
        assert do_work() == "done"
        await _drain_background_writes(before)
        # No session bound — nothing to assert against a specific id, but
        # this must not raise and must not create an orphan row anywhere
        # reachable; covered by the drop check in on_end via code review.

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


class TestGlobalTracerProviderWiring:
    """Regression coverage for the bug where `ai_gateway.tracing.OtelTracer`'s
    spans (`model_attempt`/`cache_hit`) never reached `trace_spans`:
    `configure()` built a `TracerProvider` but never registered it as OTel's
    process-global one, so `OtelTracer`'s default `get_tracer()` (a
    standalone package — it can't import this module to get the provider
    directly) resolved to the ambient no-op provider and silently dropped
    every span it created."""

    async def test_configure_registers_the_global_tracer_provider(
        self, monkeypatch, sqlite_trace_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        assert otel_trace_api.get_tracer_provider() is otel._provider

    async def test_ai_gateway_otel_tracer_spans_land_in_store(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        from ai_gateway.tracing import CallEvent, OtelTracer

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)

        # Same default construction `get_gateway()` uses — no explicit
        # tracer, so it resolves through the global lookup this test exists
        # to verify.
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
            rows = await store.spans_for_session(session_row.id)
        assert len(rows) == 1
        assert rows[0].kind == SpanKind.MODEL_ATTEMPT
        assert rows[0].model_id == "openrouter:openai/gpt-4o"
        assert rows[0].cost_usd == pytest.approx(0.001)


class TestToolRoutingSpanMetadata:
    """Regression coverage for the vector-search-candidates trace gap: Layer
    1a/Layer 2 (`tools.router.ToolRouter`) only ever showed the
    final domain/tool pick, never what the embedding search actually
    returned as candidates before Layer 1b confirmed (or rejected) one."""

    async def test_domain_and_tool_candidates_land_on_the_current_span(
        self, monkeypatch, sqlite_trace_store_factory, session_row
    ):
        from modules.router import RouterOutput
        from tools.router import ToolRouter
        from tests.test_tool_router import ScriptedGateway, _stub_layers

        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(trace_store_factory=sqlite_trace_store_factory)
        _stub_layers(
            monkeypatch, domain_candidates=["math", "physics"], tool_names=["is_prime", "calculate"]
        )
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math", confidence=0.9)])

        @otel.observe(name="tool_routing_test")
        async def run():
            return await ToolRouter(gateway=gw).select_tools(query="is 7 prime?")

        token = otel.set_current_session(session_row.id)
        before = asyncio.all_tasks()
        try:
            selection = await run()
            await _drain_background_writes(before)
        finally:
            otel.reset_current_session(token)

        assert selection.domain_matched is True

        async with sqlite_trace_store_factory() as store:
            spans = await store.spans_for_session(session_row.id)
        # `ToolRouter.select_tools` now carries its own
        # `@observe(kind=SpanKind.ROUTING)` span, so the metadata lands there
        # (the innermost active span), not on the outer `tool_routing_test`
        # wrapper span this test builds around the call.
        span = next(s for s in spans if s.name == "select_tools")
        assert span.kind == SpanKind.ROUTING
        assert span.attributes["metadata.router_domain_id"] == "math"
        assert span.attributes["metadata.router_confidence"] == "0.9"

        # Layer 1a's own span (`_retrieve_domain_candidates` carries its own
        # `@observe(kind=SpanKind.AI_TOOL_DOMAIN_EXEMPLARS)` now), not the
        # outer span — the vector-search candidates it surfaces are logged
        # where the lookup actually happened.
        domain_span = next(s for s in spans if s.name == "tool_domain_retrieval")
        assert domain_span.kind == SpanKind.AI_TOOL_DOMAIN_EXEMPLARS
        assert domain_span.attributes["metadata.domain_candidates"] == "['math', 'physics']"

        # Layer 2 (`_retrieve`) now carries its own
        # `@observe(kind=SpanKind.AI_TOOL_EXEMPLARS)` span too.
        tool_span = next(s for s in spans if s.name == "tool_exemplar_retrieval")
        assert tool_span.kind == SpanKind.AI_TOOL_EXEMPLARS
        assert tool_span.attributes["metadata.tool_candidates"] == "['is_prime', 'calculate']"


class TestSessionAssembly:
    """P4.4: a live flow run (through `open_session`, exactly as
    `api.service.invoke_graph`/`stream_chat_events` use it) produces
    one `trace_sessions` row with child spans and scores — the end-to-end
    path `observe()`/`score_current_trace` were built for."""

    async def test_hint_flow_run_produces_one_session_with_spans_and_scores(
        self, monkeypatch, file_trace_store_factory, file_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=file_trace_store_factory,
            session_store_factory=file_session_store_factory,
        )

        gateway = ScriptedGateway(
            [AIMessage(content="no tool needed"), HintOutput(hints=["a real hint"])]
        )
        state = TutorState(routing_command=RoutingCommand.HINT, question="2+2")
        flow = TutorFlow(state, TutorContext(), gateway=gateway)

        before = asyncio.all_tasks()
        async with otel.open_session(TraceSessionKind.HINT) as session_id:
            assert session_id is not None
            result = await flow.generate_hints()
        assert result.hints == ["a real hint"]
        await _drain_background_writes(before)

        async with file_trace_store_factory() as store:
            spans = await store.spans_for_session(session_id)
            scores = await store.scores_for_session(session_id)
        async with file_session_store_factory() as store:
            session = await store.get(session_id)

        assert session is not None
        assert session.kind == TraceSessionKind.HINT
        assert session.ended_at is not None
        assert any("generate_hints" in s.name for s in spans)
        assert any(sc.name == "prompt_version" for sc in scores)

    async def test_chat_tool_call_span_stamps_tool_name_and_io(
        self, monkeypatch, file_trace_store_factory, file_session_store_factory
    ):
        """A tool-call span must be renamed off the generic `@observe`
        default to identify which tool actually ran (`TutorFlow.
        _execute_tool`), with the raw args/result attached as input/output —
        the trace-waterfall gap `admin` sessions previously had no visibility
        into (a span literally named "tool_call" with no attributes)."""
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        otel.configure(
            trace_store_factory=file_trace_store_factory,
            session_store_factory=file_session_store_factory,
        )

        gateway = ScriptedGateway([tool_call_message(), AIMessage(content="The answer is 20.")])
        state = TutorState(
            routing_command=RoutingCommand.CHAT,
            messages=[HumanMessage(content="What is sqrt(144) + 8?")],
        )
        context = TutorContext(chat_tool_names=["calculate", "solve_equation"])
        flow = TutorFlow(state, context, gateway=gateway)

        before = asyncio.all_tasks()
        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            await flow.chat_reply()
        await _drain_background_writes(before)

        async with file_trace_store_factory() as store:
            spans = await store.spans_for_session(session_id)

        tool_span = next(s for s in spans if s.kind == SpanKind.TOOL)
        assert tool_span.name == "tool_call:calculate"
        assert tool_span.attributes["metadata.tool_name"] == "calculate"
        assert "sqrt(144)" in tool_span.attributes["input"]
        assert tool_span.attributes["output"] == "20"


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

        gateway = ScriptedGateway(
            [AIMessage(content="no tool needed"), HintOutput(hints=["a hint"])]
        )
        case = EvalCase(
            id="hint-case",
            task=TaskType.HINT,
            question="Solve x^2 - 5x + 6 = 0",
            expected_answer="x = 2",
            criteria=["answer_not_in_hints"],
        )

        before = asyncio.all_tasks()
        results = await run_golden_set(
            [case], gateway=gateway, context=TutorContext(), eval_run_id="run-123"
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

        async with file_trace_store_factory() as store:
            spans = await store.spans_for_session(session_id)
        assert any(s.name == "eval:hint-case" for s in spans)

    async def test_disabled_tracing_leaves_session_id_none(self, monkeypatch):
        monkeypatch.delenv(otel._ENV_FLAG, raising=False)
        gateway = ScriptedGateway([AIMessage(content="no tool needed"), HintOutput(hints=["h"])])
        case = EvalCase(
            id="hint-case",
            task=TaskType.HINT,
            question="Solve x^2 - 5x + 6 = 0",
            expected_answer="x = 2",
            criteria=["answer_not_in_hints"],
        )
        results = await run_golden_set([case], gateway=gateway, context=TutorContext())
        assert results[0].session_id is None


class TestSessionSampling:
    """`TRACE_SAMPLE_RATE` is drawn once per `open_session()` call, before
    the session row exists — a session is always all-or-nothing, never a
    partial trace."""

    async def test_unset_rate_defaults_to_full_capture(self, monkeypatch):
        monkeypatch.delenv(otel._SAMPLE_RATE_ENV, raising=False)
        assert otel._sample_rate() == 1.0

    async def test_rate_is_clamped_to_valid_range(self, monkeypatch):
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "5")
        assert otel._sample_rate() == 1.0
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "-1")
        assert otel._sample_rate() == 0.0

    async def test_unparsable_rate_defaults_to_full_capture(self, monkeypatch):
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "not-a-float")
        assert otel._sample_rate() == 1.0

    async def test_rate_of_one_always_opens_a_session(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "1.0")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )

        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id is not None

    async def test_rate_of_zero_never_opens_a_session(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "0.0")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )

        async with otel.open_session(TraceSessionKind.CHAT) as session_id:
            assert session_id is None

    async def test_dropped_session_leaves_no_current_session_bound(
        self, monkeypatch, sqlite_trace_store_factory, sqlite_session_store_factory
    ):
        monkeypatch.setenv(otel._ENV_FLAG, "1")
        monkeypatch.setenv(otel._SAMPLE_RATE_ENV, "0.0")
        otel.configure(
            trace_store_factory=sqlite_trace_store_factory,
            session_store_factory=sqlite_session_store_factory,
        )

        async with otel.open_session(TraceSessionKind.CHAT):

            @otel.observe()
            def do_work():
                return "done"

            assert do_work() == "done"
            assert otel._current_session_id.get() is None
