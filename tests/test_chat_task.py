"""Tests for chat-as-a-Hatchet-task (`api.chat_task`, ADR 0020).

Two things are worth pinning here beyond the SSE protocol `test_app.py`
already covers end-to-end:

1. The **back-pressure config** — one turn at a time per user, queued rather
   than rejected, plus a per-user rate limit. It's declarative, so a typo
   (wrong CEL key, a strategy that cancels instead of queues) would silently
   change production behaviour with every other test still green.
2. The **task input carries a path, never bytes** (ADR 0005) — the queue is
   durable storage, so an image leaking into it is a real regression.
"""

import json

from langchain_core.messages import HumanMessage

from api import chat_task as chat_task_module
from api import service
from api.chat_task import ChatTaskInput, chat_turn, run_chat_turn
from api.schemas import ChatRequest
from orchestrator import ConcurrencyLimitStrategy, RateLimitDuration
from orchestrator.settings import get_hatchet_settings
from settings import RagSettings
from tests.conftest import FakeObjectStore


class _FakeSnapshot:
    def __init__(self, values):
        self.values = values


class _FakeGraph:
    def __init__(self, values):
        self._values = values

    async def aget_state(self, config):
        return _FakeSnapshot(self._values)


class TestBackPressureConfig:
    """`hatchet.task(...)` hangs these off the single underlying `Task`, not
    the enclosing `WorkflowConfig` (whose `.concurrency` stays None) — read
    them where they actually land, or the assertions pass vacuously."""

    @property
    def _task(self):
        return chat_turn.tasks[0]

    def test_serializes_one_turn_at_a_time_per_user(self):
        (expression,) = self._task.concurrency

        assert expression.max_runs == 1
        # Keyed on the caller, not globally — one user's turn must never
        # queue behind a stranger's.
        assert expression.expression == "input.user_id"

    def test_queues_rather_than_cancels(self):
        """GROUP_ROUND_ROBIN is the strategy that makes a second turn *wait*.
        CANCEL_IN_PROGRESS would bin tokens already paid for; CANCEL_NEWEST
        would drop the user's message."""
        (expression,) = self._task.concurrency

        assert expression.limit_strategy == ConcurrencyLimitStrategy.GROUP_ROUND_ROBIN

    def test_rate_limits_per_user_per_minute(self):
        (limit,) = self._task.rate_limits

        assert limit.key_expr == "input.user_id"
        assert limit.units == 1
        # The SDK has already lowered this to its proto form, where
        # `duration` is an int enum rather than the `RateLimitDuration`
        # StrEnum that was passed in — resolve the name rather than
        # comparing an int to a string and always failing.
        duration = limit.DESCRIPTOR.fields_by_name["duration"]
        assert (
            duration.enum_type.values_by_number[limit.duration].name
            == RateLimitDuration.MINUTE.value
        )

    def test_rate_limit_value_comes_from_settings(self):
        """Baked in at import from `HatchetSettings.hatchet_chat_rate_limit`
        (so a change needs a restart, not just an env edit)."""
        (limit,) = self._task.rate_limits

        assert limit.limit_values_expr == str(get_hatchet_settings().hatchet_chat_rate_limit)

    def test_execution_timeout_outlives_a_real_turn(self):
        """The SDK defaults to 60s, which a tool loop on a slow provider
        would blow through."""
        assert self._task.execution_timeout.total_seconds() >= 300

    def test_does_not_retry(self):
        """A failed turn already streamed an `error` to a client who moved
        on; a silent re-run would bill a second call nobody reads."""
        assert self._task.retries == 0


class TestTaskInput:
    def test_carries_the_image_path_not_the_bytes(self):
        """ADR 0005: paths cross persistence boundaries, base64 doesn't."""
        fields = set(ChatTaskInput.model_fields)

        assert "image_path" in fields
        assert "chat_image_block" not in fields
        assert not fields & {"image", "image_bytes", "image_data"}

    def test_carries_a_user_id_not_a_user_row(self):
        payload = ChatTaskInput(user_id="7", thread_id="t-1", message="hi").model_dump_json()

        # No email/password hash can reach the queue via this shape.
        assert json.loads(payload) == {
            "user_id": "7",
            "thread_id": "t-1",
            "message": "hi",
            "image_path": None,
        }


class TestRunChatTurn:
    async def test_forwards_each_event_as_a_json_frame(self, monkeypatch):
        """The task's whole job: relay `stream_chat_events` onto the
        orchestrator's stream without reshaping the protocol."""

        async def _fake_build(*args, **kwargs):
            return ("state", "context", [])

        async def _fake_events(*args, **kwargs):
            yield {"event": "status", "data": '{"status": "answering"}'}
            yield {"event": "token", "data": "42"}
            yield {"event": "done", "data": "{}"}

        monkeypatch.setattr(chat_task_module.service, "build_chat_state_and_context", _fake_build)
        monkeypatch.setattr(chat_task_module.service, "stream_chat_events", _fake_events)

        frames: list[str] = []

        async def _put(chunk: str) -> None:
            frames.append(chunk)

        await run_chat_turn(ChatTaskInput(user_id="1", thread_id="t", message="hi"), _put)

        assert [json.loads(f) for f in frames] == [
            {"event": "status", "data": '{"status": "answering"}'},
            {"event": "token", "data": "42"},
            {"event": "done", "data": "{}"},
        ]

    async def test_does_not_emit_a_thread_event(self, monkeypatch):
        """The route emits `thread` itself before subscribing — Hatchet drops
        events published before a consumer attaches, so it must not ride the
        stream."""

        async def _fake_build(*args, **kwargs):
            return ("state", "context", [])

        async def _fake_events(*args, **kwargs):
            yield {"event": "token", "data": "hi"}

        monkeypatch.setattr(chat_task_module.service, "build_chat_state_and_context", _fake_build)
        monkeypatch.setattr(chat_task_module.service, "stream_chat_events", _fake_events)

        frames: list[str] = []

        async def _put(chunk: str) -> None:
            frames.append(chunk)

        await run_chat_turn(ChatTaskInput(user_id="1", thread_id="t", message="hi"), _put)

        assert "thread" not in [json.loads(f)["event"] for f in frames]

    async def test_returns_a_summary_of_the_turn(self, monkeypatch):
        """The result becomes the Hatchet run's output — a concise summary,
        with the streamed tokens joined into a reply preview."""

        async def _fake_build(*args, **kwargs):
            return ("state", "context", [])

        async def _fake_events(*args, **kwargs):
            yield {"event": "token", "data": "hello "}
            yield {"event": "token", "data": "world"}
            yield {"event": "done", "data": "{}"}

        monkeypatch.setattr(chat_task_module.service, "build_chat_state_and_context", _fake_build)
        monkeypatch.setattr(chat_task_module.service, "stream_chat_events", _fake_events)

        async def _put(chunk: str) -> None:
            return None

        result = await run_chat_turn(ChatTaskInput(user_id="1", thread_id="t", message="hi"), _put)

        assert result.thread_id == "t"
        assert result.ok is True
        assert result.reply_chars == len("hello world")
        assert result.reply_preview == "hello world"
        assert result.error is None

    async def test_result_reports_a_streamed_error(self, monkeypatch):
        """An `error` event marks the turn not-ok and carries the error text."""

        async def _fake_build(*args, **kwargs):
            return ("state", "context", [])

        async def _fake_events(*args, **kwargs):
            yield {"event": "error", "data": "GatewayError: all providers down"}

        monkeypatch.setattr(chat_task_module.service, "build_chat_state_and_context", _fake_build)
        monkeypatch.setattr(chat_task_module.service, "stream_chat_events", _fake_events)

        async def _put(chunk: str) -> None:
            return None

        result = await run_chat_turn(ChatTaskInput(user_id="1", thread_id="t", message="hi"), _put)

        assert result.ok is False
        assert result.reply_chars == 0
        assert result.error == "GatewayError: all providers down"


class TestRelay:
    async def test_emits_thread_before_dispatching(self, monkeypatch):
        """The thread id must reach the client even if the run never starts
        — it's how the client addresses follow-up turns."""
        dispatched = []

        async def _dispatch(input, **kwargs):
            dispatched.append(input)
            raise RuntimeError("engine unreachable")

        monkeypatch.setattr(chat_task_module.chat_turn, "aio_run_no_wait", _dispatch)

        events = [
            event
            async for event in chat_task_module.stream_chat_via_orchestrator(
                "thread-9", chat_task_module.ChatRequest(message="hi"), "1"
            )
        ]

        assert events[0] == {"event": "thread", "data": "thread-9"}
        assert dispatched  # thread was emitted first, then the dispatch ran

    async def test_reports_an_orchestrator_failure_as_an_error_event(self, monkeypatch):
        """An unreachable engine must surface to the client, not close the
        stream silently."""

        async def _dispatch(input, **kwargs):
            raise RuntimeError("engine unreachable")

        monkeypatch.setattr(chat_task_module.chat_turn, "aio_run_no_wait", _dispatch)

        events = [
            event
            async for event in chat_task_module.stream_chat_via_orchestrator(
                "t", chat_task_module.ChatRequest(message="hi"), "1"
            )
        ]

        assert events[-1]["event"] == "error"
        assert "engine unreachable" in events[-1]["data"]

    async def test_blocks_a_full_thread_without_dispatching(self, monkeypatch):
        """A thread over its length cap gets a terminal `thread_full` event and
        the turn is never dispatched to the worker."""

        async def _full(graph, thread_id):
            return {"event": "thread_full", "data": "{}"}

        monkeypatch.setattr(chat_task_module.service, "thread_full_event", _full)

        dispatched = []

        async def _dispatch(input, **kwargs):
            dispatched.append(input)
            raise AssertionError("a full thread must not be dispatched")

        monkeypatch.setattr(chat_task_module.chat_turn, "aio_run_no_wait", _dispatch)

        events = [
            event
            async for event in chat_task_module.stream_chat_via_orchestrator(
                "t", chat_task_module.ChatRequest(message="hi"), "1"
            )
        ]

        assert events == [
            {"event": "thread", "data": "t"},
            {"event": "thread_full", "data": "{}"},
        ]
        assert not dispatched

    async def test_relays_frames_verbatim(self, monkeypatch):
        class _Ref:
            workflow_run_id = "run-1"

        async def _dispatch(input, **kwargs):
            return _Ref()

        async def _subscribe(workflow_run_id):
            assert workflow_run_id == "run-1"
            yield json.dumps({"event": "token", "data": "hello"})
            yield json.dumps({"event": "done", "data": "{}"})

        monkeypatch.setattr(chat_task_module.chat_turn, "aio_run_no_wait", _dispatch)
        monkeypatch.setattr(chat_task_module.hatchet.runs, "subscribe_to_stream", _subscribe)

        events = [
            event
            async for event in chat_task_module.stream_chat_via_orchestrator(
                "t", chat_task_module.ChatRequest(message="hi"), "1"
            )
        ]

        assert events == [
            {"event": "thread", "data": "t"},
            {"event": "token", "data": "hello"},
            {"event": "done", "data": "{}"},
        ]


class TestThreadCap:
    """`service.thread_full_event` enforces the per-thread length cap
    (`Settings.max_thread_tokens`), measured on the thread's accumulated
    conversation tokens read from the checkpointer."""

    async def test_blocks_and_carries_a_summary_when_over_cap(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=100)
        )

        async def _fake_summary(messages, **kwargs):
            return "carry-over summary"

        monkeypatch.setattr(service, "summarize_for_handoff", _fake_summary)

        graph = _FakeGraph(
            {
                "total_tokens_used": 250,
                "chat_summary": "prior rolling summary",
                "messages": [HumanMessage(content="hi")],
            }
        )
        event = await service.thread_full_event(graph, "t")

        assert event["event"] == service.SSEEventType.THREAD_FULL
        data = json.loads(event["data"])
        assert data["tokens_used"] == 250
        assert data["limit"] == 100
        assert data["summary"] == "carry-over summary"
        assert data["message"] == service.THREAD_FULL_MESSAGE

    async def test_allows_a_thread_under_cap(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=100)
        )
        graph = _FakeGraph({"total_tokens_used": 50})

        assert await service.thread_full_event(graph, "t") is None

    async def test_allows_a_fresh_thread_with_no_checkpoint(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=100)
        )
        graph = _FakeGraph({})  # no prior state → reads 0

        assert await service.thread_full_event(graph, "t") is None

    async def test_disabled_cap_never_reads_state(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=0)
        )

        class _Boom:
            async def aget_state(self, config):
                raise AssertionError("must not read state when the cap is disabled")

        assert await service.thread_full_event(_Boom(), "t") is None


class TestThreadContextUsage:
    """`service.thread_context_usage` powers the context ring on page load /
    thread switch (not only the live `done` event). Denominator is the hard
    cap (`MAX_THREAD_TOKENS`) when on, else the model's context window."""

    async def test_denominator_is_the_cap_when_on(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=20000)
        )
        graph = _FakeGraph({"total_tokens_used": 4391, "context_window": 131072})

        usage = await service.thread_context_usage(graph, "t")

        assert usage is not None
        assert usage.used == 4391
        assert usage.total == 20000  # the cap, not the 131072 model window

    async def test_none_before_any_turn_completed(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=20000)
        )
        graph = _FakeGraph({})  # no total_tokens_used yet

        assert await service.thread_context_usage(graph, "t") is None

    async def test_falls_back_to_context_window_when_cap_disabled(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=0)
        )
        graph = _FakeGraph({"total_tokens_used": 500, "context_window": 131072})

        usage = await service.thread_context_usage(graph, "t")

        assert usage is not None
        assert usage.total == 131072

    async def test_none_when_cap_disabled_and_no_window(self, monkeypatch):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=0)
        )
        graph = _FakeGraph({"total_tokens_used": 500})  # no context_window

        assert await service.thread_context_usage(graph, "t") is None


class _FakeExperimentStore:
    """Best-effort per `assign_running_experiments`: a store that fails (or,
    here, just returns no running experiments) never blocks a turn."""

    async def list_running(self):
        return []


class TestBuildChatStateCarriesForwardAccumulatorFields:
    """`build_chat_state_and_context` must seed every non-`messages` field
    on the fresh `RagState` from the checkpoint, not leave it at the class
    default — `chat_graph.astream(state, ...)` merges this whole object
    into the graph's channels every turn, and for a `list`/`int`-typed field
    that merge overwrites the channel with this object's value even when
    it's just the type default. Leaving `document_ids`/`pending_document_streak`
    at their defaults silently wiped a pinned "stay on document" scope (and
    a building streak) on the very next turn, no matter what the previous
    turn had just persisted — the model's own document-focus notice kept
    re-firing every turn instead of once. See `agents.flows.rag_flow`'s
    "stay on document" feature and `RagState`."""

    async def _build(self, monkeypatch, graph, **overrides):
        monkeypatch.setattr(
            service, "get_settings", lambda: RagSettings(_env_file=None, **overrides)
        )
        state, _context, _applied = await service.build_chat_state_and_context(
            graph,
            ChatRequest(message="how does QLoRA compare?"),
            FakeObjectStore(),
            "1",
            _FakeExperimentStore(),
            "t",
        )
        return state

    async def test_carries_forward_document_focus_state(self, monkeypatch):
        graph = _FakeGraph(
            {
                "document_ids": ["doc-1"],
                "pending_document_id": None,
                "pending_document_streak": 0,
                "total_tokens_used": 606,
                "condensed_message_count": 2,
                "chat_summary": "prior summary",
                "context_window": 131072,
            }
        )

        state = await self._build(monkeypatch, graph)

        assert state.document_ids == ["doc-1"]
        assert state.pending_document_id is None
        assert state.pending_document_streak == 0
        assert state.total_tokens_used == 606
        assert state.condensed_message_count == 2
        assert state.chat_summary == "prior summary"
        assert state.context_window == 131072
        # The new human turn is still the only message on the *input* —
        # the checkpointer's own `add_messages` reducer appends it to the
        # persisted history; this function must not also inject the past
        # conversation into `messages`.
        assert len(state.messages) == 1

    async def test_carries_forward_a_pending_but_unconfirmed_candidate(self, monkeypatch):
        """The exact case that was breaking: a candidate detected but not
        yet confirmed/streak-pinned must still be pending next turn, not
        reset to a fresh, never-before-seen candidate."""
        graph = _FakeGraph(
            {
                "document_ids": [],
                "pending_document_id": "doc-1",
                "pending_document_streak": 1,
            }
        )

        state = await self._build(monkeypatch, graph)

        assert state.pending_document_id == "doc-1"
        assert state.pending_document_streak == 1

    async def test_fresh_thread_with_no_checkpoint_uses_defaults(self, monkeypatch):
        graph = _FakeGraph({})

        state = await self._build(monkeypatch, graph)

        assert state.document_ids == []
        assert state.pending_document_id is None
        assert state.pending_document_streak == 0
        assert state.total_tokens_used == 0
        assert state.condensed_message_count == 0
        assert state.chat_summary is None
        assert state.context_window is None
