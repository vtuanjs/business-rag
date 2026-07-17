"""Tests for PostgresRetrievalEvalCatalogStore / PostgresRetrievalEvalRunStore —
in-memory SQLite, no real Postgres, same rule the rest of the storage-layer
tests follow."""

from datetime import timedelta

import pytest

from pkg.utils import naive_utcnow
from storages.postgres.models import (
    RetrievalEvalCaseResult,
    RetrievalEvalCaseRow,
    RetrievalEvalRun,
    RetrievalEvalSuite,
)
from storages.postgres.store import (
    PostgresRetrievalEvalCatalogStore,
    PostgresRetrievalEvalRunStore,
)


@pytest.fixture
async def catalog(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresRetrievalEvalCatalogStore(session)


@pytest.fixture
async def runs(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresRetrievalEvalRunStore(session)


def _case(case_id: str, *, chunks: list[str] | None = None) -> RetrievalEvalCaseRow:
    return RetrievalEvalCaseRow(
        suite_id="",  # set by create_suite
        case_id=case_id,
        query=f"query {case_id}",
        relevant_chunk_ids=chunks if chunks is not None else ["chunk-1"],
    )


class TestCatalog:
    async def test_create_suite_with_cases(self, catalog):
        suite = RetrievalEvalSuite(name="labelled-set", description="imported")
        await catalog.create_suite(suite, [_case("c1"), _case("c2", chunks=["a", "b"])])

        suites = await catalog.list_suites()
        assert [s.name for s in suites] == ["labelled-set"]

        cases = await catalog.cases_for_suite(suite.id)
        assert [c.case_id for c in cases] == ["c1", "c2"]
        assert cases[1].relevant_chunk_ids == ["a", "b"]
        assert all(c.suite_id == suite.id for c in cases)

    async def test_get_suite_and_delete(self, catalog):
        suite = RetrievalEvalSuite(name="ds")
        await catalog.create_suite(suite, [_case("c1")])

        assert (await catalog.get_suite(suite.id)).name == "ds"

        assert await catalog.delete_suite(suite.id) is True
        assert await catalog.get_suite(suite.id) is None
        assert await catalog.cases_for_suite(suite.id) == []

    async def test_delete_missing_suite_returns_false(self, catalog):
        assert await catalog.delete_suite("nope") is False


class TestRuns:
    async def test_create_and_get_run_keeps_config_snapshot(self, runs):
        run = RetrievalEvalRun(
            suite_id="s1",
            config={"query_expansion_enabled": False},
            k_values=[1, 5],
        )
        created = await runs.create_run(run)
        assert created.status == "RUNNING"

        fetched = await runs.get_run(created.id)
        assert fetched.config == {"query_expansion_enabled": False}
        assert fetched.k_values == [1, 5]

    async def test_add_result_is_idempotent_on_run_and_case(self, runs):
        run = await runs.create_run(RetrievalEvalRun(suite_id="s1"))
        first = RetrievalEvalCaseResult(
            run_id=run.id, case_id="c1", query="q", retrieved=["x"], metrics={"mrr": 0.5}
        )
        await runs.add_result(first)
        # Same (run_id, case_id) redelivered with a new outcome → upsert in place.
        await runs.add_result(
            RetrievalEvalCaseResult(
                run_id=run.id, case_id="c1", query="q", retrieved=["y", "z"], metrics={"mrr": 1.0}
            )
        )

        results = await runs.results_for_run(run.id)
        assert len(results) == 1
        assert results[0].retrieved == ["y", "z"]
        assert results[0].metrics == {"mrr": 1.0}

    async def test_finish_run_denormalizes_aggregate(self, runs):
        run = await runs.create_run(RetrievalEvalRun(suite_id="s1"))
        ended = naive_utcnow()
        await runs.finish_run(
            run.id,
            status="DONE",
            aggregate={"mrr": 0.75, "recall@5": 0.5},
            scored_count=2,
            skipped_count=1,
            total_count=3,
            ended_at=ended,
        )

        fetched = await runs.get_run(run.id)
        assert fetched.status == "DONE"
        assert fetched.aggregate == {"mrr": 0.75, "recall@5": 0.5}
        assert (fetched.scored_count, fetched.skipped_count, fetched.total_count) == (2, 1, 3)
        assert fetched.ended_at is not None

    async def test_finish_missing_run_is_a_noop(self, runs):
        await runs.finish_run(
            "nope",
            status="DONE",
            aggregate={},
            scored_count=0,
            skipped_count=0,
            total_count=0,
            ended_at=naive_utcnow(),
        )  # must not raise

    async def test_list_runs_paginates_newest_first(self, runs):
        older = await runs.create_run(
            RetrievalEvalRun(suite_id="s1", started_at=naive_utcnow() - timedelta(hours=1))
        )
        newer = await runs.create_run(RetrievalEvalRun(suite_id="s1"))
        other_suite = await runs.create_run(RetrievalEvalRun(suite_id="s2"))

        rows, has_more = await runs.list_runs(limit=2, offset=0)
        assert has_more is True
        assert rows[0].id in {newer.id, other_suite.id}

        scoped, _ = await runs.list_runs(suite_id="s1", limit=10, offset=0)
        assert [r.id for r in scoped] == [newer.id, older.id]

    async def test_list_and_get_with_suite_name_join(self, runs, catalog):
        suite = RetrievalEvalSuite(name="joined")
        await catalog.create_suite(suite, [_case("c1")])
        run = await runs.create_run(RetrievalEvalRun(suite_id=suite.id))

        rows, has_more, total = await runs.list_runs_with_suite_name(limit=10, offset=0)
        assert total == 1
        assert has_more is False
        assert rows[0][1] == "joined"

        got = await runs.get_run_with_suite_name(run.id)
        assert got[0].id == run.id
        assert got[1] == "joined"

    async def test_suite_name_is_none_when_suite_missing(self, runs):
        run = await runs.create_run(RetrievalEvalRun(suite_id="gone"))
        got = await runs.get_run_with_suite_name(run.id)
        assert got[1] is None  # LEFT JOIN — a run outlives its dataset

    async def test_stale_running_runs(self, runs):
        stale = await runs.create_run(
            RetrievalEvalRun(suite_id="s1", started_at=naive_utcnow() - timedelta(hours=2))
        )
        await runs.create_run(RetrievalEvalRun(suite_id="s1"))  # fresh
        done = await runs.create_run(
            RetrievalEvalRun(
                suite_id="s1",
                status="DONE",
                started_at=naive_utcnow() - timedelta(hours=2),
            )
        )

        found = await runs.stale_running_runs(naive_utcnow() - timedelta(hours=1))
        ids = {r.id for r in found}
        assert stale.id in ids
        assert done.id not in ids  # only RUNNING runs are reconcile candidates
        assert len(ids) == 1
