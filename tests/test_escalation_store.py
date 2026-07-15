"""Tests for PostgresEscalationStore — in-memory SQLite, no real Postgres,
same rule the rest of the storage-layer tests follow."""

import pytest

from storages.postgres.store import PostgresEscalationStore


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresEscalationStore(session)


async def _save(store, *, question="q", tool_domain="escalation"):
    return await store.save(
        tool_domain=tool_domain,
        question=question,
        model_chain=["openrouter:openai/gpt-4o"],
        thinking_budget_tokens=2048,
        reply_schema="EscalationOutput",
        reply_payload={"steps": ["step 1", "step 2"], "final_answer": "42"},
        thread_id="thread-1",
        user_id=7,
        request_id="req-1",
    )


class TestSave:
    async def test_persists_all_fields(self, store):
        row = await _save(store)
        assert row.id
        assert row.question == "q"
        assert row.reply_schema == "EscalationOutput"
        assert row.reply_payload == {"steps": ["step 1", "step 2"], "final_answer": "42"}
        assert row.thread_id == "thread-1"
        assert row.user_id == 7
        assert row.request_id == "req-1"
        assert row.promoted_at is None


class TestListPending:
    async def test_excludes_promoted_rows(self, store):
        pending = await _save(store, question="pending")
        promoted = await _save(store, question="promoted")
        await store.mark_promoted(promoted.id)

        rows = await store.list_pending()

        assert [r.id for r in rows] == [pending.id]

    async def test_scoped_to_tool_domain(self, store):
        await _save(store, question="physics gap", tool_domain="physics")
        await _save(store, question="escalation gap", tool_domain="escalation")

        rows = await store.list_pending(tool_domain="physics")

        assert [r.question for r in rows] == ["physics gap"]

    async def test_newest_first(self, store):
        await _save(store, question="older")
        await _save(store, question="newer")

        rows = await store.list_pending()

        assert [r.question for r in rows] == ["newer", "older"]

    async def test_respects_limit(self, store):
        for i in range(3):
            await _save(store, question=f"q{i}")

        rows = await store.list_pending(limit=2)

        assert len(rows) == 2


class TestMarkPromoted:
    async def test_sets_promoted_at(self, store):
        row = await _save(store)
        assert row.promoted_at is None

        promoted = await store.mark_promoted(row.id)

        assert promoted is not None
        assert promoted.promoted_at is not None

    async def test_unknown_id_returns_none(self, store):
        assert await store.mark_promoted("not-a-real-id") is None


class TestDelete:
    async def test_deletes_an_existing_row(self, store):
        row = await _save(store)

        deleted = await store.delete(row.id)

        assert deleted is True
        assert await store.list_pending() == []

    async def test_unknown_id_returns_false(self, store):
        assert await store.delete("not-a-real-id") is False
