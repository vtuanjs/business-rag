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

from api import chat_task as chat_task_module
from api.chat_task import ChatTaskInput, chat_turn, run_chat_turn
from orchestrator import ConcurrencyLimitStrategy, RateLimitDuration
from orchestrator.settings import get_hatchet_settings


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
