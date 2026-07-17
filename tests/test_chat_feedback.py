"""Thumbs feedback on a chat message — the capture side of the "feedback
loops (thumbs -> eval set)" LLMOps item (folding captured feedback into an
eval set is a separate, not-yet-built step). Feedback is keyed on
`(thread_id, message_index)`, the same 0-based position a client already
uses to address a message via `GET /chat/threads/{id}`'s paginated history —
there is no other per-message id in this repo."""

from langchain_core.messages import AIMessage

from api import runtime as runtime_module


async def _register_and_login(client, email: str) -> dict:
    await client.post("/auth/register", json={"email": email, "password": "password123"})
    response = await client.post("/auth/login", json={"email": email, "password": "password123"})
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


async def _create_owned_thread(client, headers, monkeypatch, reply: str = "ok") -> str:
    async def fake_astream(state, config, context=None, stream_mode=None):
        yield ("updates", {"chat": {"messages": [AIMessage(content=reply)]}})

    monkeypatch.setattr(runtime_module.get_chat_graph(), "astream", fake_astream)
    async with client.stream(
        "POST", "/chat/stream", json={"message": reply}, headers=headers
    ) as response:
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
    thread_line = next(line for line in body.decode().splitlines() if line.startswith("data:"))
    return thread_line.removeprefix("data:").strip()


async def test_submit_feedback_persists_a_thumbs_up_rating(client, auth_headers, monkeypatch):
    thread_id = await _create_owned_thread(client, auth_headers, monkeypatch)

    response = await client.post(
        f"/chat/threads/{thread_id}/messages/1/feedback",
        json={"rating": "UP", "comment": "great answer"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == thread_id
    assert body["message_index"] == 1
    assert body["rating"] == "UP"
    assert body["comment"] == "great answer"
    assert body["id"]
    assert body["created_at"]


async def test_submit_feedback_persists_a_thumbs_down_rating_without_a_comment(
    client, auth_headers, monkeypatch
):
    thread_id = await _create_owned_thread(client, auth_headers, monkeypatch)

    response = await client.post(
        f"/chat/threads/{thread_id}/messages/0/feedback",
        json={"rating": "DOWN"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["rating"] == "DOWN"
    assert body["comment"] is None


async def test_submit_feedback_requires_authentication(client):
    response = await client.post("/chat/threads/some-id/messages/0/feedback", json={"rating": "UP"})
    assert response.status_code == 401


async def test_submit_feedback_404s_for_a_thread_the_caller_does_not_own(client, monkeypatch):
    owner_headers = await _register_and_login(client, "feedback-owner@example.com")
    other_headers = await _register_and_login(client, "feedback-other@example.com")
    thread_id = await _create_owned_thread(client, owner_headers, monkeypatch)

    response = await client.post(
        f"/chat/threads/{thread_id}/messages/0/feedback",
        json={"rating": "UP"},
        headers=other_headers,
    )

    assert response.status_code == 404


async def test_resubmitting_feedback_for_the_same_message_updates_in_place(
    client, auth_headers, monkeypatch
):
    """A second rating from the same user on the same (thread_id,
    message_index) updates the existing row rather than creating a
    duplicate — the id stays the same and the rating/comment reflect the
    latest submission."""
    thread_id = await _create_owned_thread(client, auth_headers, monkeypatch)

    first = await client.post(
        f"/chat/threads/{thread_id}/messages/1/feedback",
        json={"rating": "DOWN", "comment": "not helpful"},
        headers=auth_headers,
    )
    second = await client.post(
        f"/chat/threads/{thread_id}/messages/1/feedback",
        json={"rating": "UP", "comment": "actually it was fine"},
        headers=auth_headers,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["id"] == second.json()["id"]
    assert second.json()["rating"] == "UP"
    assert second.json()["comment"] == "actually it was fine"


async def test_feedback_is_scoped_per_message_index(client, auth_headers, monkeypatch):
    """Ratings on two different message_index values in the same thread
    don't collide with each other."""
    thread_id = await _create_owned_thread(client, auth_headers, monkeypatch)

    first = await client.post(
        f"/chat/threads/{thread_id}/messages/0/feedback",
        json={"rating": "UP"},
        headers=auth_headers,
    )
    second = await client.post(
        f"/chat/threads/{thread_id}/messages/1/feedback",
        json={"rating": "DOWN"},
        headers=auth_headers,
    )

    assert first.json()["id"] != second.json()["id"]
    assert first.json()["message_index"] == 0
    assert second.json()["message_index"] == 1
