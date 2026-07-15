"""Tests for `evals.criteria_catalog.sync_criteria`'s DB mirror — in-memory
SQLite, no real Postgres, same rule the rest of the storage-layer tests
follow."""

import pytest

from evals.criteria_catalog import criterion_content_hash, sync_criteria
from evals.runner import Criterion
from storages.postgres.store import PostgresCriteriaCatalogStore


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresCriteriaCatalogStore(session)


class TestSyncCriteria:
    async def test_sync_upserts_every_criterion(self, store, monkeypatch):
        monkeypatch.setattr(
            "evals.criteria_catalog.get_criteria_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        result = await sync_criteria()
        assert result.upserted == len(list(Criterion))
        assert result.skipped == 0
        assert result.pruned == 0
        hashes = await store.get_content_hashes()
        assert set(hashes) == {c.value for c in Criterion}

    async def test_sync_skips_unchanged_criteria(self, store, monkeypatch):
        monkeypatch.setattr(
            "evals.criteria_catalog.get_criteria_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_criteria()
        result = await sync_criteria()
        assert result.upserted == 0
        assert result.skipped == len(list(Criterion))

    async def test_force_rewrites_even_when_unchanged(self, store, monkeypatch):
        monkeypatch.setattr(
            "evals.criteria_catalog.get_criteria_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_criteria()
        result = await sync_criteria(force=True)
        assert result.upserted == len(list(Criterion))
        assert result.skipped == 0

    async def test_synced_rows_carry_case_type_and_description(self, store, monkeypatch):
        monkeypatch.setattr(
            "evals.criteria_catalog.get_criteria_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_criteria()
        rows = {row.id: row for row in await store.list_criteria()}
        assert rows["tool_was_called"].case_type == "CODE_EVAL"
        assert rows["solution_correct"].case_type == "LLM_EVAL"
        assert rows["tool_was_called"].description
        assert rows["tool_was_called"].threshold == pytest.approx(0.9)

    def test_content_hash_stable_per_criterion(self):
        assert criterion_content_hash(Criterion.TOOL_WAS_CALLED) == criterion_content_hash(
            Criterion.TOOL_WAS_CALLED
        )
        assert criterion_content_hash(Criterion.TOOL_WAS_CALLED) != criterion_content_hash(
            Criterion.SOLUTION_CORRECT
        )


class _FakeAsyncCtx:
    """Wraps an already-open store as an async context manager, so
    `sync_criteria`'s `async with get_criteria_catalog_store() as store`
    reuses the test's in-memory-SQLite-backed store instead of opening a
    real Postgres session."""

    def __init__(self, store):
        self._store = store

    async def __aenter__(self):
        return self._store

    async def __aexit__(self, *exc_info):
        return False
