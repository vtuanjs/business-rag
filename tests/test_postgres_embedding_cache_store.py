"""Tests for `storages.postgres.PostgresEmbeddingCacheStore`/
`PostgresSemanticCacheStore` — in-memory SQLite, no real Postgres, same
rule the rest of the storage-layer tests follow. Unlike every other
Postgres*Store test, `PostgresEmbeddingCacheStore` doesn't take an injected
session — it opens its own per call (see its docstring), so these tests
patch `get_engine` instead. Backed by its own `semantic_cache_entries`
table, separate from `tool_escalations` — see `storages.postgres.models.
SemanticCacheEntry` for why."""

import pytest

from storages.postgres.models import EscalationStatus
from storages.postgres.store import PostgresEmbeddingCacheStore, PostgresSemanticCacheStore
from tests.factories import make_tool_escalation


async def _seed_escalation(session, *, status: EscalationStatus) -> str:
    escalation = make_tool_escalation(status=status)
    session.add(escalation)
    await session.commit()
    await session.refresh(escalation)
    return escalation.id


@pytest.fixture
async def engine(sqlite_engine, monkeypatch):
    # PostgresEmbeddingCacheStore opens its own sessions via
    # `new_session_factory()`, which calls `session.get_engine()` — point that
    # at the in-memory test engine.
    monkeypatch.setattr("storages.postgres.session.get_engine", lambda: sqlite_engine)
    return sqlite_engine


@pytest.fixture
async def session_store(engine, sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresSemanticCacheStore(session)


class TestFindSimilar:
    async def test_no_rows_returns_none(self, engine):
        backend = PostgresEmbeddingCacheStore()
        assert (
            await backend.find_similar(
                namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
            )
            is None
        )

    async def test_matching_embedding_above_threshold_is_returned(self, engine):
        backend = PostgresEmbeddingCacheStore()
        await backend.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref="escalation-1",
        )

        found = await backend.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert found["payload"] == {"final_answer": "42"}
        assert found["source_ref"] == "escalation-1"
        assert found["similarity"] == pytest.approx(1.0)
        assert isinstance(found["entry_id"], str)

    async def test_below_threshold_returns_none(self, engine):
        backend = PostgresEmbeddingCacheStore()
        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        payload = await backend.find_similar(
            namespace="EscalationOutput", embedding=[0.0, 1.0], threshold=0.9
        )

        assert payload is None

    async def test_mismatched_namespace_returns_none(self, engine):
        backend = PostgresEmbeddingCacheStore()
        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        payload = await backend.find_similar(
            namespace="SomeOtherSchema", embedding=[1.0, 0.0], threshold=0.9
        )

        assert payload is None

    async def test_lookup_failure_returns_none(self, engine, monkeypatch):
        def _broken_engine():
            raise RuntimeError("db down")

        monkeypatch.setattr("storages.postgres.session.get_engine", _broken_engine)
        backend = PostgresEmbeddingCacheStore()

        assert (
            await backend.find_similar(
                namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
            )
            is None
        )


class TestSave:
    async def test_persists_and_is_found_by_a_fresh_store(self, engine):
        backend = PostgresEmbeddingCacheStore()

        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )

        found = await PostgresEmbeddingCacheStore().find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )
        assert found["payload"] == {"final_answer": "42"}

    async def test_save_failure_is_swallowed(self, engine, monkeypatch):
        def _broken_engine():
            raise RuntimeError("db down")

        monkeypatch.setattr("storages.postgres.session.get_engine", _broken_engine)
        backend = PostgresEmbeddingCacheStore()

        await backend.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "42"}
        )


class TestDeleteByRef:
    async def test_deletes_entries_tagged_with_the_ref(self, engine):
        backend = PostgresEmbeddingCacheStore()
        await backend.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref="escalation-1",
        )

        await backend.delete_by_ref("escalation-1")

        payload = await backend.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )
        assert payload is None

    async def test_leaves_entries_with_a_different_ref(self, engine):
        backend = PostgresEmbeddingCacheStore()
        await backend.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref="escalation-1",
        )

        await backend.delete_by_ref("escalation-2")

        found = await backend.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )
        assert found["payload"] == {"final_answer": "42"}

    async def test_delete_failure_is_swallowed(self, engine, monkeypatch):
        def _broken_engine():
            raise RuntimeError("db down")

        monkeypatch.setattr("storages.postgres.session.get_engine", _broken_engine)
        backend = PostgresEmbeddingCacheStore()

        await backend.delete_by_ref("escalation-1")


class TestSemanticCacheStoreSessionLevel:
    """`PostgresSemanticCacheStore` itself, with an injected session — the
    lower-level class `PostgresEmbeddingCacheStore` composes."""

    async def test_returns_the_best_match_among_several(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[0.1, 0.99], payload={"final_answer": "far"}
        )
        await session_store.save(
            namespace="EscalationOutput", embedding=[0.99, 0.1], payload={"final_answer": "close"}
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.5
        )

        assert hit["payload"] == {"final_answer": "close"}

    async def test_rows_with_no_embedding_are_skipped(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=None, payload={"final_answer": "no embedding"}
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.0
        )

        assert hit is None


class TestEscalationStatusRetiresCacheEntry:
    """A cache entry linked (via `source_ref`) to a `DONE`/`SKIPPED`
    escalation is no longer served — the read-time complement to the
    promote-command's `delete_by_ref`."""

    @pytest.mark.parametrize("status", [EscalationStatus.DONE, EscalationStatus.SKIPPED])
    async def test_terminal_status_excludes_the_entry(self, engine, session_store, status):
        escalation_id = await _seed_escalation(session_store._session, status=status)
        await session_store.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref=escalation_id,
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert hit is None

    @pytest.mark.parametrize(
        "status",
        [EscalationStatus.NEW, EscalationStatus.IN_PROGRESS, EscalationStatus.QA],
    )
    async def test_non_terminal_status_still_served(self, engine, session_store, status):
        escalation_id = await _seed_escalation(session_store._session, status=status)
        await session_store.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref=escalation_id,
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert hit["payload"] == {"final_answer": "42"}

    async def test_entry_with_no_linked_escalation_still_served(self, session_store):
        # An opaque/unlinked source_ref (no matching escalation row) is kept —
        # the outer join's NULL side.
        await session_store.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "42"},
            source_ref="not-an-escalation-id",
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.9
        )

        assert hit["payload"] == {"final_answer": "42"}

    async def test_falls_through_to_next_best_when_closest_is_retired(self, engine, session_store):
        # The single closest match being retired must not hide a valid,
        # slightly-further match behind it.
        done_id = await _seed_escalation(session_store._session, status=EscalationStatus.DONE)
        await session_store.save(
            namespace="EscalationOutput",
            embedding=[1.0, 0.0],
            payload={"final_answer": "retired"},
            source_ref=done_id,
        )
        await session_store.save(
            namespace="EscalationOutput",
            embedding=[0.9, 0.1],
            payload={"final_answer": "live"},
        )

        hit = await session_store.find_similar(
            namespace="EscalationOutput", embedding=[1.0, 0.0], threshold=0.5
        )

        assert hit["payload"] == {"final_answer": "live"}


class TestAdminBrowseAndRevoke:
    """`list_entries`/`get_entry`/`delete_entry`/`clear_all` — the `/admin`
    AI Gateway Semantic Cache panel's read/revoke surface, distinct from the
    embedding-ranked `find_similar` the runtime cache path uses."""

    async def test_list_entries_filters_by_namespace(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        await session_store.save(
            namespace="OtherSchema", embedding=[0.0, 1.0], payload={"final_answer": "b"}
        )

        rows, has_more, total = await session_store.list_entries(
            namespace="EscalationOutput", limit=10, offset=0
        )

        assert has_more is False
        assert total == 1
        assert [r.payload["final_answer"] for r in rows] == ["a"]

    async def test_list_entries_no_namespace_returns_everything(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        await session_store.save(
            namespace="OtherSchema", embedding=[0.0, 1.0], payload={"final_answer": "b"}
        )

        rows, has_more, total = await session_store.list_entries(namespace=None, limit=10, offset=0)

        assert has_more is False
        assert total == 2
        assert len(rows) == 2

    async def test_list_entries_paginates_with_has_more(self, session_store):
        for i in range(3):
            await session_store.save(
                namespace="EscalationOutput",
                embedding=[1.0, 0.0],
                payload={"final_answer": str(i)},
            )

        page1, has_more1, total1 = await session_store.list_entries(
            namespace=None, limit=2, offset=0
        )
        page2, has_more2, total2 = await session_store.list_entries(
            namespace=None, limit=2, offset=2
        )

        assert len(page1) == 2 and has_more1 is True and total1 == 3
        assert len(page2) == 1 and has_more2 is False and total2 == 3

    async def test_get_entry_returns_none_for_unknown_id(self, session_store):
        assert await session_store.get_entry("does-not-exist") is None

    async def test_get_entry_returns_the_row(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        rows, _, _ = await session_store.list_entries(namespace=None, limit=10, offset=0)
        entry_id = rows[0].id

        found = await session_store.get_entry(entry_id)

        assert found is not None
        assert found.payload == {"final_answer": "a"}

    async def test_delete_entry_removes_the_row(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        rows, _, _ = await session_store.list_entries(namespace=None, limit=10, offset=0)
        entry_id = rows[0].id

        assert await session_store.delete_entry(entry_id) is True
        assert await session_store.get_entry(entry_id) is None
        assert await session_store.delete_entry(entry_id) is False

    async def test_clear_all_scoped_to_namespace_leaves_others(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        await session_store.save(
            namespace="OtherSchema", embedding=[0.0, 1.0], payload={"final_answer": "b"}
        )

        deleted = await session_store.clear_all(namespace="EscalationOutput")

        assert deleted == 1
        remaining, _, _ = await session_store.list_entries(namespace=None, limit=10, offset=0)
        assert [r.namespace for r in remaining] == ["OtherSchema"]

    async def test_clear_all_no_namespace_deletes_everything(self, session_store):
        await session_store.save(
            namespace="EscalationOutput", embedding=[1.0, 0.0], payload={"final_answer": "a"}
        )
        await session_store.save(
            namespace="OtherSchema", embedding=[0.0, 1.0], payload={"final_answer": "b"}
        )

        deleted = await session_store.clear_all(namespace=None)

        assert deleted == 2
        remaining, _, _ = await session_store.list_entries(namespace=None, limit=10, offset=0)
        assert remaining == []
