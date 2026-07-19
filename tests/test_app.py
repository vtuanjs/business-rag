"""API-layer tests: gateway failures must be surfaced to the client, never
swallowed by an SSE stream closing silently or an unhandled 500; the chat
UI's live status line must be driven by `status` SSE events emitted mid-flow
via `emit_status`; and chat threads must stay scoped to the user that
created them."""

from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from ai_gateway import GatewayError
from agents import checkpointer as checkpointer_module
from api import app as app_module
from api import runtime as runtime_module
from api import service as service_module
from status import emit_status


async def _stream_chat_body(client, auth_headers, monkeypatch, fake_astream) -> str:
    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    async with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "what does our refund policy say?"},
        headers=auth_headers,
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    return body.decode()


@pytest.mark.parametrize(
    "exc",
    [GatewayError("no tool-capable model in chain")],
)
async def test_chat_stream_emits_error_event_on_gateway_error(
    client, auth_headers, monkeypatch, exc
):
    async def fake_astream(state, config, context=None, stream_mode=None):
        raise exc
        yield  # pragma: no cover — makes this an async generator

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert "event: error" in text
    assert str(exc) in text
    assert "event: done" not in text


async def test_chat_stream_requires_authentication(client):
    async with client.stream(
        "POST", "/chat/stream", json={"message": "what does our refund policy say?"}
    ) as response:
        assert response.status_code == 401


async def test_chat_stream_emits_status_events_from_the_flow(client, auth_headers, monkeypatch):
    """The custom stream channel carries `emit_status` payloads out as SSE
    `status` events, in the order the flow emits them; the final reply then
    arrives as `token` events."""

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("custom", {"status": "routing"})
        yield ("custom", {"status": "selecting_tools"})
        yield ("custom", {"status": "calling_tool", "tool": "search_documents"})
        yield ("custom", {"status": "answering"})
        yield (
            "updates",
            {"chat": {"messages": [AIMessage(content="Refunds within 30 days [1].")]}},
        )

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert 'event: status\r\ndata: {"status": "routing"}' in text
    assert '"status": "selecting_tools"' in text
    assert '"status": "calling_tool", "tool": "search_documents"' in text
    assert '"status": "answering"' in text
    # The reply is chunked word-by-word into token events, so assert on a
    # distinctive chunk rather than the whole string.
    assert "event: token" in text
    assert "30" in text
    assert "event: done" in text


async def test_chat_stream_relays_real_tokens_and_skips_post_hoc_chunking(
    client, auth_headers, monkeypatch
):
    """When `RagFlow.chat_reply` streams the reply itself (via
    `emit_token`), the custom-channel `token` payloads must be relayed as-is
    — the post-hoc word chunker must not also re-chunk the final message."""

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("custom", {"status": "answering"})
        yield ("custom", {"token": "Refunds "})
        yield ("custom", {"token": "within 30 days."})
        yield ("updates", {"chat": {"messages": [AIMessage(content="Refunds within 30 days.")]}})

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert text.count("event: token") == 2
    assert "event: token\r\ndata: Refunds \r\n\r\n" in text
    assert "event: token\r\ndata: within 30 days." in text
    assert "event: done" in text


async def test_chat_stream_done_event_has_empty_payload(client, auth_headers, monkeypatch):
    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content="ordinary reply")]}})

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert "event: done\r\ndata: {}" in text


async def test_chat_stream_retries_when_checkpoint_drops_before_any_token(
    client, auth_headers, monkeypatch
):
    """A connection the DB closed mid-turn — before any token reached the
    client — is retried once, so the client sees a clean reply instead of the
    `consuming input failed: server closed the connection unexpectedly` error."""
    import psycopg

    from api import service as service_module

    attempts = {"n": 0}
    slept: list[float] = []

    async def fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr(service_module.asyncio, "sleep", fake_sleep)

    async def fake_astream(state, config, context=None, stream_mode=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise psycopg.OperationalError("server closed the connection unexpectedly")
            yield  # pragma: no cover — makes this an async generator
        yield ("updates", {"chat": {"messages": [AIMessage(content="Refunds within 30 days.")]}})

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert attempts["n"] == 2  # retried exactly once
    assert slept == [service_module._CHECKPOINT_RETRY_BASE_SECONDS]  # backed off before retrying
    assert "event: error" not in text
    assert "event: done" in text
    assert "Refunds" in text


async def test_chat_stream_does_not_retry_after_tokens_streamed(client, auth_headers, monkeypatch):
    """Once tokens have gone to the client, a checkpoint drop must surface as
    an error event — a re-run would double the streamed reply."""
    import psycopg

    attempts = {"n": 0}

    async def fake_astream(state, config, context=None, stream_mode=None):
        attempts["n"] += 1
        yield ("custom", {"token": "Refunds "})
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    text = await _stream_chat_body(client, auth_headers, monkeypatch, fake_astream)
    assert attempts["n"] == 1  # not retried — a token already went out
    assert "event: error" in text


def test_emit_status_is_a_no_op_outside_a_graph_run():
    # No graph run / stream writer in context — must not raise.
    emit_status("routing")
    emit_status("calling_tool", tool="search_documents")


async def test_lifespan_swaps_chat_graph_to_a_postgres_checkpointer(monkeypatch):
    """The chat graph starts life on an in-memory checkpointer (so the module
    stays importable with no live Postgres — see the ASGITransport-based
    `client` fixture, which never runs `lifespan`); a real server run must
    swap it for a Postgres-backed one so history survives restarts. It lives
    in `api.runtime` because the chat task needs it too (ADR 0020)."""
    calls = []

    class FakePool:
        # `new_checkpoint_pool` passes `check=AsyncConnectionPool.check_connection`
        # (stale-connection validation), so the stand-in must expose it too.
        @staticmethod
        async def check_connection(conn):
            pass

        def __init__(self, **kwargs):
            calls.append(("pool_init", kwargs))

        async def open(self):
            calls.append(("pool_open",))

        async def close(self):
            calls.append(("pool_close",))

    class FakeSaver(InMemorySaver):
        """Subclasses a real `BaseCheckpointSaver` — `StateGraph.compile`
        rejects a duck-typed stand-in (`ensure_valid_checkpointer` does an
        `isinstance` check) — and adds the `setup()` `AsyncPostgresSaver`
        has but `InMemorySaver` doesn't, so `lifespan` can call it."""

        def __init__(self, pool):
            super().__init__()
            calls.append(("saver_init", pool))

        async def setup(self):
            calls.append(("saver_setup",))

    async def fake_ensure_bucket():
        calls.append(("ensure_bucket",))

    monkeypatch.setattr(checkpointer_module, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(runtime_module, "AsyncPostgresSaver", FakeSaver)
    monkeypatch.setattr(app_module, "ensure_bucket", fake_ensure_bucket)
    original_chat_graph = runtime_module.get_chat_graph()

    async with app_module.lifespan(app_module.app):
        assert isinstance(runtime_module.get_chat_graph().checkpointer, FakeSaver)
        assert runtime_module.get_chat_graph() is not original_chat_graph

    # The checkpointer swap opens its pool and runs the saver's one-time setup
    # right after the bucket check; other best-effort startup tasks may open
    # their own short-lived pools (e.g. the harvest catch-up via
    # `open_checkpointed_graph`), so assert this swap's prefix, not every pool.
    kinds = [c[0] for c in calls]
    assert kinds[:5] == ["ensure_bucket", "pool_init", "pool_open", "saver_init", "saver_setup"]
    # ...and the long-lived checkpointer pool is closed on shutdown.
    assert kinds[-1] == "pool_close"


def test_checkpoint_pool_enables_tcp_keepalives(monkeypatch):
    """Idle checkpoint connections behind a NAT (Colima locally, a firewall in
    prod) get silently dropped into a half-open socket the checkout `check`
    can't catch, so a follow-up turn's `aget_tuple` dies with "server closed
    the connection unexpectedly". Keepalives on every pooled connection are
    what prevent that — regression-guard the recipe carries them."""
    captured = {}

    class FakePool:
        # `new_checkpoint_pool` reads `AsyncConnectionPool.check_connection`
        # for its `check=` kwarg, so the stand-in must expose it too.
        @staticmethod
        async def check_connection(conn):
            pass

        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(checkpointer_module, "AsyncConnectionPool", FakePool)
    checkpointer_module.new_checkpoint_pool()

    conn_kwargs = captured["kwargs"]
    assert conn_kwargs["keepalives"] == 1
    assert conn_kwargs["keepalives_idle"] == 30
    assert conn_kwargs["keepalives_interval"] == 10
    assert conn_kwargs["keepalives_count"] == 5


async def _register_and_login(client, email: str) -> dict:
    await client.post("/auth/register", json={"email": email, "password": "password123"})
    response = await client.post("/auth/login", json={"email": email, "password": "password123"})
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


async def test_a_user_cannot_read_another_users_chat_thread(client, monkeypatch):
    owner_headers = await _register_and_login(client, "owner@example.com")
    other_headers = await _register_and_login(client, "other@example.com")

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content="the answer is 42")]}})

    class FakeSnapshot:
        values = {"messages": [AIMessage(content="the answer is 42")]}

    async def fake_aget_state(config):
        return FakeSnapshot()

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    monkeypatch.setattr(runtime_module.get_chat_graph(), "aget_state", fake_aget_state)
    async with client.stream(
        "POST", "/chat/stream", json={"message": "hi"}, headers=owner_headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    thread_id = thread_line.removeprefix("data:").strip()

    owner_response = await client.get(f"/chat/threads/{thread_id}", headers=owner_headers)
    other_response = await client.get(f"/chat/threads/{thread_id}", headers=other_headers)

    assert owner_response.status_code == 200
    assert other_response.status_code == 404


async def test_get_chat_thread_returns_role_and_content(client, auth_headers, monkeypatch):
    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content="ok")]}})

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    async with client.stream(
        "POST", "/chat/stream", json={"message": "hi"}, headers=auth_headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    thread_id = thread_line.removeprefix("data:").strip()

    class FakeSnapshot:
        values = {
            "messages": [HumanMessage(content="solve it"), AIMessage(content="Final answer: 42")]
        }

    async def fake_aget_state(config):
        return FakeSnapshot()

    monkeypatch.setattr(runtime_module.get_chat_graph(), "aget_state", fake_aget_state)

    response = await client.get(f"/chat/threads/{thread_id}", headers=auth_headers)
    messages = response.json()["messages"]

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "solve it"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Final answer: 42"


async def test_get_chat_thread_paginates_messages_scroll_up_style(
    client, auth_headers, monkeypatch
):
    """Older messages are fetched page-by-page via `before`/`next_before`,
    newest page first — the shape the web client uses to lazy-load history
    as the user scrolls up."""

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content="ok")]}})

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    async with client.stream(
        "POST", "/chat/stream", json={"message": "hi"}, headers=auth_headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    thread_id = thread_line.removeprefix("data:").strip()

    full_history = []
    for i in range(5):
        full_history.append(HumanMessage(content=f"q{i}"))
        full_history.append(AIMessage(content=f"a{i}"))

    class FakeSnapshot:
        values = {"messages": full_history}

    async def fake_aget_state(config):
        return FakeSnapshot()

    monkeypatch.setattr(runtime_module.get_chat_graph(), "aget_state", fake_aget_state)

    page1 = await client.get(f"/chat/threads/{thread_id}?limit=4", headers=auth_headers)
    body1 = page1.json()
    assert [m["content"] for m in body1["messages"]] == ["q3", "a3", "q4", "a4"]
    assert body1["has_more"] is True
    assert body1["next_before"] == 6

    page2 = await client.get(
        f"/chat/threads/{thread_id}?limit=4&before={body1['next_before']}",
        headers=auth_headers,
    )
    body2 = page2.json()
    assert [m["content"] for m in body2["messages"]] == ["q1", "a1", "q2", "a2"]
    assert body2["has_more"] is True
    assert body2["next_before"] == 2

    page3 = await client.get(
        f"/chat/threads/{thread_id}?limit=4&before={body2['next_before']}",
        headers=auth_headers,
    )
    body3 = page3.json()
    assert [m["content"] for m in body3["messages"]] == ["q0", "a0"]
    assert body3["has_more"] is False
    assert body3["next_before"] is None


async def _create_owned_thread(
    client, headers, monkeypatch, messages_by_thread: dict, reply: str = "ok"
) -> str:
    """Creates a thread via the real streaming endpoint (so ownership is a
    real DB row), and registers its first message in `messages_by_thread` so
    a single shared `aget_state` fake (see the caller) can answer
    `list_chat_threads`' per-thread title lookup for every thread created
    this way."""

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content=reply)]}})

    async def fake_aget_state(config):
        thread_id = config["configurable"]["thread_id"]

        class FakeSnapshot:
            # An unknown thread (e.g. the per-thread cap check during the very
            # turn that creates it, before it's registered here) has no state
            # yet — real aget_state returns empty values, not a KeyError.
            values = {"messages": messages_by_thread.get(thread_id, [])}

        return FakeSnapshot()

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    monkeypatch.setattr(runtime_module.get_chat_graph(), "aget_state", fake_aget_state)
    async with client.stream(
        "POST", "/chat/stream", json={"message": reply}, headers=headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    thread_id = thread_line.removeprefix("data:").strip()
    messages_by_thread[thread_id] = [HumanMessage(content=reply)]
    return thread_id


async def test_pin_and_unpin_chat_thread_reorders_the_sidebar(client, auth_headers, monkeypatch):
    messages_by_thread: dict = {}
    older = await _create_owned_thread(
        client, auth_headers, monkeypatch, messages_by_thread, reply="older thread"
    )
    newer = await _create_owned_thread(
        client, auth_headers, monkeypatch, messages_by_thread, reply="newer thread"
    )

    before = await client.get("/chat/threads", headers=auth_headers)
    assert [t["thread_id"] for t in before.json()["threads"]] == [newer, older]

    pin_response = await client.post(f"/chat/threads/{older}/pin", headers=auth_headers)
    assert pin_response.status_code == 204

    after_pin = await client.get("/chat/threads", headers=auth_headers)
    threads = after_pin.json()["threads"]
    assert [t["thread_id"] for t in threads] == [older, newer]
    assert [t["pinned"] for t in threads] == [True, False]

    unpin_response = await client.delete(f"/chat/threads/{older}/pin", headers=auth_headers)
    assert unpin_response.status_code == 204

    after_unpin = await client.get("/chat/threads", headers=auth_headers)
    assert [t["thread_id"] for t in after_unpin.json()["threads"]] == [newer, older]


async def test_get_chat_thread_context_reports_usage_against_the_cap(
    client, auth_headers, monkeypatch
):
    from settings import RagSettings

    messages_by_thread: dict = {}
    thread_id = await _create_owned_thread(
        client, auth_headers, monkeypatch, messages_by_thread, reply="q"
    )

    monkeypatch.setattr(
        service_module, "get_settings", lambda: RagSettings(_env_file=None, max_thread_tokens=20000)
    )

    async def fake_aget_state(config):
        class FakeSnapshot:
            values = {"total_tokens_used": 4391, "context_window": 131072}

        return FakeSnapshot()

    monkeypatch.setattr(runtime_module.get_chat_graph(), "aget_state", fake_aget_state)

    response = await client.get(f"/chat/threads/{thread_id}/context", headers=auth_headers)
    assert response.status_code == 200
    usage = response.json()["context_usage"]
    assert usage["used"] == 4391
    # Denominator is MAX_THREAD_TOKENS, not the 131072 model context window.
    assert usage["total"] == 20000


async def test_get_chat_thread_context_404s_for_a_thread_the_caller_does_not_own(
    client, monkeypatch
):
    owner_headers = await _register_and_login(client, "ctx-owner@example.com")
    other_headers = await _register_and_login(client, "ctx-other@example.com")
    thread_id = await _create_owned_thread(client, owner_headers, monkeypatch, {})

    response = await client.get(f"/chat/threads/{thread_id}/context", headers=other_headers)
    assert response.status_code == 404


async def test_pin_chat_thread_requires_authentication(client):
    response = await client.post("/chat/threads/some-id/pin")
    assert response.status_code == 401


async def test_pin_chat_thread_404s_for_a_thread_the_caller_does_not_own(client, monkeypatch):
    owner_headers = await _register_and_login(client, "pin-owner@example.com")
    other_headers = await _register_and_login(client, "pin-other@example.com")
    thread_id = await _create_owned_thread(client, owner_headers, monkeypatch, {})

    response = await client.post(f"/chat/threads/{thread_id}/pin", headers=other_headers)
    assert response.status_code == 404


async def test_rename_chat_thread_overrides_the_derived_title(client, auth_headers, monkeypatch):
    messages_by_thread: dict = {}
    thread_id = await _create_owned_thread(
        client, auth_headers, monkeypatch, messages_by_thread, reply="original question"
    )

    rename_response = await client.patch(
        f"/chat/threads/{thread_id}", json={"title": "Custom title"}, headers=auth_headers
    )
    assert rename_response.status_code == 204

    threads = await client.get("/chat/threads", headers=auth_headers)
    assert threads.json()["threads"][0]["title"] == "Custom title"


async def test_rename_chat_thread_requires_authentication(client):
    response = await client.patch("/chat/threads/some-id", json={"title": "x"})
    assert response.status_code == 401


async def test_rename_chat_thread_404s_for_a_thread_the_caller_does_not_own(client, monkeypatch):
    owner_headers = await _register_and_login(client, "rename-owner@example.com")
    other_headers = await _register_and_login(client, "rename-other@example.com")
    thread_id = await _create_owned_thread(client, owner_headers, monkeypatch, {})

    response = await client.patch(
        f"/chat/threads/{thread_id}", json={"title": "nope"}, headers=other_headers
    )
    assert response.status_code == 404


async def test_delete_chat_thread_removes_it_and_its_history(client, auth_headers, monkeypatch):
    messages_by_thread: dict = {}
    thread_id = await _create_owned_thread(
        client, auth_headers, monkeypatch, messages_by_thread, reply="throwaway thread"
    )

    delete_response = await client.delete(f"/chat/threads/{thread_id}", headers=auth_headers)
    assert delete_response.status_code == 204

    threads = await client.get("/chat/threads", headers=auth_headers)
    assert thread_id not in [t["thread_id"] for t in threads.json()["threads"]]

    get_response = await client.get(f"/chat/threads/{thread_id}", headers=auth_headers)
    assert get_response.status_code == 404


async def test_delete_chat_thread_requires_authentication(client):
    response = await client.delete("/chat/threads/some-id")
    assert response.status_code == 401


async def test_delete_chat_thread_404s_for_a_thread_the_caller_does_not_own(client, monkeypatch):
    owner_headers = await _register_and_login(client, "delete-owner@example.com")
    other_headers = await _register_and_login(client, "delete-other@example.com")
    thread_id = await _create_owned_thread(client, owner_headers, monkeypatch, {})

    response = await client.delete(f"/chat/threads/{thread_id}", headers=other_headers)
    assert response.status_code == 404


class _FakeSnapshot:
    def __init__(self, messages):
        self.values = {"messages": messages}


class _FakeChatGraph:
    """Stands in for `chat_graph` in the `list_chat_threads` pagination
    tests below — only `aget_state` is exercised (per-page title lookups);
    ordering/paging is now done by `_FakeChatThreadStore` (mirroring the
    real Postgres `ORDER BY ... LIMIT/OFFSET` query), not by scanning the
    checkpointer. `checkpointer.adelete_thread` is faked too, for the
    delete-thread unit test below."""

    def __init__(self, messages_by_thread: dict[str, list]):
        self._messages_by_thread = messages_by_thread
        self.deleted_thread_ids: list[str] = []
        self.checkpointer = self

    async def aget_state(self, config):
        thread_id = config["configurable"]["thread_id"]
        return _FakeSnapshot(self._messages_by_thread[thread_id])

    async def adelete_thread(self, thread_id: str) -> None:
        self.deleted_thread_ids.append(thread_id)


class _FakeOwner:
    def __init__(
        self, thread_id: str, created_at, pinned_at=None, user_id: int = 1, custom_title=None
    ):
        self.thread_id = thread_id
        self.created_at = created_at
        self.pinned_at = pinned_at
        self.user_id = user_id
        self.custom_title = custom_title


class _FakeChatThreadStore:
    def __init__(self, owners: list):
        self._owners = {o.thread_id: o for o in owners}

    def _sorted_owners(self):
        # Pinned first (most-recently-pinned first), then newest-created
        # first — same invariant the real `ORDER BY pinned_at DESC NULLS
        # LAST, created_at DESC` query guarantees.
        return sorted(
            self._owners.values(),
            key=lambda o: (o.pinned_at is None, -(o.pinned_at or o.created_at).timestamp()),
        )

    async def list_owners_for_user(self, user_id: int, *, limit: int, offset: int):
        owners = self._sorted_owners()
        page = owners[offset : offset + limit]
        return page, offset + limit < len(owners)

    async def get_owner(self, thread_id):
        return self._owners.get(thread_id)

    async def create_owner(self, *, thread_id, user_id):
        raise NotImplementedError

    async def set_pinned(self, thread_id, pinned):
        owner = self._owners.get(thread_id)
        if owner is None:
            return None
        owner.pinned_at = datetime.now(UTC) if pinned else None
        return owner

    async def rename(self, thread_id, title):
        owner = self._owners.get(thread_id)
        if owner is None:
            return None
        owner.custom_title = title
        return owner

    async def delete_owner(self, thread_id):
        if thread_id not in self._owners:
            return False
        del self._owners[thread_id]
        return True


class _FakeUser:
    id = 1


async def test_list_chat_threads_paginates_newest_first():
    messages_by_thread = {f"t{i}": [HumanMessage(content=f"question {i}")] for i in range(5)}
    owners = [_FakeOwner(f"t{i}", datetime(2026, 1, i + 1, tzinfo=UTC)) for i in range(5)]
    chat_graph = _FakeChatGraph(messages_by_thread)
    store = _FakeChatThreadStore(owners)

    page1 = await service_module.list_chat_threads(
        chat_graph, _FakeUser(), store, limit=2, offset=0
    )
    assert [t.thread_id for t in page1.threads] == ["t4", "t3"]
    assert page1.has_more is True

    page2 = await service_module.list_chat_threads(
        chat_graph, _FakeUser(), store, limit=2, offset=2
    )
    assert [t.thread_id for t in page2.threads] == ["t2", "t1"]
    assert page2.has_more is True

    page3 = await service_module.list_chat_threads(
        chat_graph, _FakeUser(), store, limit=2, offset=4
    )
    assert [t.thread_id for t in page3.threads] == ["t0"]
    assert page3.has_more is False


async def test_list_chat_threads_puts_pinned_threads_first():
    messages_by_thread = {f"t{i}": [HumanMessage(content=f"question {i}")] for i in range(3)}
    owners = [_FakeOwner(f"t{i}", datetime(2026, 1, i + 1, tzinfo=UTC)) for i in range(3)]
    chat_graph = _FakeChatGraph(messages_by_thread)
    store = _FakeChatThreadStore(owners)

    # t0 is the oldest thread — pinning it should float it above t1/t2
    # despite them being created later.
    await service_module.set_chat_thread_pinned("t0", _FakeUser(), store, pinned=True)

    page = await service_module.list_chat_threads(
        chat_graph, _FakeUser(), store, limit=10, offset=0
    )
    assert [t.thread_id for t in page.threads] == ["t0", "t2", "t1"]
    assert [t.pinned for t in page.threads] == [True, False, False]


async def test_set_chat_thread_pinned_404s_for_a_thread_the_caller_does_not_own():
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC), user_id=2)
    store = _FakeChatThreadStore([owner])

    with pytest.raises(service_module.HTTPException) as exc_info:
        await service_module.set_chat_thread_pinned("t0", _FakeUser(), store, pinned=True)
    assert exc_info.value.status_code == 404


async def test_list_chat_threads_prefers_custom_title_over_derived_title():
    messages_by_thread = {"t0": [HumanMessage(content="original question")]}
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC), custom_title="Renamed")
    chat_graph = _FakeChatGraph(messages_by_thread)
    store = _FakeChatThreadStore([owner])

    page = await service_module.list_chat_threads(chat_graph, _FakeUser(), store, limit=10)
    assert page.threads[0].title == "Renamed"


async def test_rename_chat_thread_updates_the_stored_title():
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC))
    store = _FakeChatThreadStore([owner])

    await service_module.rename_chat_thread("t0", _FakeUser(), store, title="New title")
    assert (await store.get_owner("t0")).custom_title == "New title"


async def test_rename_chat_thread_service_404s_for_a_thread_the_caller_does_not_own():
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC), user_id=2)
    store = _FakeChatThreadStore([owner])

    with pytest.raises(service_module.HTTPException) as exc_info:
        await service_module.rename_chat_thread("t0", _FakeUser(), store, title="nope")
    assert exc_info.value.status_code == 404


async def test_delete_chat_thread_removes_the_owner_row_and_the_checkpoint():
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC))
    store = _FakeChatThreadStore([owner])
    chat_graph = _FakeChatGraph({})

    await service_module.delete_chat_thread(chat_graph, "t0", _FakeUser(), store)
    assert await store.get_owner("t0") is None
    assert chat_graph.deleted_thread_ids == ["t0"]


async def test_delete_chat_thread_service_404s_for_a_thread_the_caller_does_not_own():
    owner = _FakeOwner("t0", datetime(2026, 1, 1, tzinfo=UTC), user_id=2)
    store = _FakeChatThreadStore([owner])
    chat_graph = _FakeChatGraph({})

    with pytest.raises(service_module.HTTPException) as exc_info:
        await service_module.delete_chat_thread(chat_graph, "t0", _FakeUser(), store)
    assert exc_info.value.status_code == 404
    assert chat_graph.deleted_thread_ids == []


async def test_upload_file_round_trip(client, auth_headers):
    response = await client.post(
        "/files",
        files={"file": ("q.png", b"fake png bytes", "image/png")},
        headers=auth_headers,
    )
    assert response.status_code == 200
    path = response.json()["path"]
    assert path.startswith("/files/")

    get_response = await client.get(path, headers=auth_headers)
    assert get_response.status_code == 200
    assert get_response.content == b"fake png bytes"
    assert get_response.headers["content-type"] == "image/png"


async def test_upload_file_accepts_a_document_content_type(client, auth_headers):
    response = await client.post(
        "/files",
        files={"file": ("report.pdf", b"%PDF-1.4 fake", "application/pdf")},
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert response.json()["path"].startswith("/files/")


async def test_upload_file_derives_extension_from_content_type_map(client, auth_headers):
    """`extension = content_type.split("/")[-1]` used to produce a bogus
    extension for markdown/plain/docx uploads (e.g. `text/markdown` ->
    `.markdown`, which Docling's format sniffing doesn't recognize) -
    `CONTENT_TYPE_EXTENSIONS` fixes this."""
    response = await client.post(
        "/files",
        files={"file": ("policy.md", b"# hello", "text/markdown")},
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert response.json()["path"].endswith(".md")

    response = await client.post(
        "/files",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert response.json()["path"].endswith(".txt")

    response = await client.post(
        "/files",
        files={
            "file": (
                "report.docx",
                b"fake docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert response.json()["path"].endswith(".docx")


async def test_upload_file_rejects_unsupported_content_type(client, auth_headers):
    response = await client.post(
        "/files",
        files={"file": ("q.exe", b"not a supported type", "application/x-msdownload")},
        headers=auth_headers,
    )
    assert response.status_code == 415


async def test_get_file_404s_for_a_key_uploaded_by_another_user(client):
    owner_headers = await _register_and_login(client, "file-owner@example.com")
    other_headers = await _register_and_login(client, "file-other@example.com")

    upload = await client.post(
        "/files",
        files={"file": ("q.png", b"bytes", "image/png")},
        headers=owner_headers,
    )
    path = upload.json()["path"]

    owner_get = await client.get(path, headers=owner_headers)
    other_get = await client.get(path, headers=other_headers)

    assert owner_get.status_code == 200
    assert other_get.status_code == 404


async def test_chat_stream_persists_image_path_not_base64(client, auth_headers, monkeypatch):
    """The checkpointed message must carry the markdown-embedded path, never
    the uploaded bytes — that's what keeps the checkpointer table small."""
    upload = await client.post(
        "/files",
        files={"file": ("q.png", b"fake png bytes", "image/png")},
        headers=auth_headers,
    )
    path = upload.json()["path"]

    captured_state = {}

    async def fake_astream(state, config, context=None, stream_mode=None):
        captured_state["state"] = state
        captured_state["context"] = context
        yield ("updates", {"chat": {"messages": [AIMessage(content="I see a picture")]}})

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    async with client.stream(
        "POST",
        "/chat/stream",
        json={"message": "what is this?", "image_path": path},
        headers=auth_headers,
    ) as response:
        async for _ in response.aiter_bytes():
            pass

    persisted_content = captured_state["state"].messages[0].content
    assert persisted_content == f"what is this?\n\n![attached image]({path})"
    assert "fake png bytes".encode().hex() not in persisted_content
    assert captured_state["context"].chat_image_block == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,ZmFrZSBwbmcgYnl0ZXM="},
    }


async def test_stream_chat_events_passes_int_user_id_to_open_session(monkeypatch):
    """Regression: the chat task carries `user_id` as a *string* (ADR 0020),
    but `TraceSession.user_id` is an int column — passing the string straight
    through made `open_session`'s row insert raise (asyncpg int-encode), so
    every chat turn silently wrote no trace session. `stream_chat_events` must
    coerce it to int. Caught only against a real DB (the suite's OTEL is off),
    so this asserts the coercion directly."""
    from contextlib import asynccontextmanager

    captured = {}

    @asynccontextmanager
    async def fake_open_session(kind, *, user_id=None, **kwargs):
        captured["user_id"] = user_id
        yield "session-id"

    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content="ok")]}})

    monkeypatch.setattr(service_module, "open_session", fake_open_session)

    async for _ in service_module.stream_chat_events(
        FakeGraph(fake_astream), "thread-1", None, None, "42"
    ):
        pass

    assert captured["user_id"] == 42
    assert isinstance(captured["user_id"], int)


class FakeGraph:
    def __init__(self, astream):
        self.astream = astream
