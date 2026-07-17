"""Unit tests for `evals.retrieval_tasks`: the one-task-per-run execution
persists a result per scored case, denormalizes the aggregate, records an ERROR
rather than leaving a run RUNNING forever, applies the run's config overrides to
the injected settings (the A/B seam), and reconciles orphaned RUNNING runs. Fake
retriever + in-memory SQLite — no models, DB, or network."""

from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from evals import retrieval_tasks as tasks_module
from pkg.utils import naive_utcnow
from storages.postgres.models import (
    RetrievalEvalCaseRow,
    RetrievalEvalRun,
    RetrievalEvalSuite,
)
from storages.postgres.store import (
    PostgresRetrievalEvalCatalogStore,
    PostgresRetrievalEvalRunStore,
)


@pytest.fixture
def patch_task_stores(monkeypatch, sqlite_session_factory):
    @asynccontextmanager
    async def _run_store_factory():
        async with sqlite_session_factory() as session:
            yield PostgresRetrievalEvalRunStore(session)

    @asynccontextmanager
    async def _catalog_store_factory():
        async with sqlite_session_factory() as session:
            yield PostgresRetrievalEvalCatalogStore(session)

    monkeypatch.setattr(tasks_module, "get_retrieval_eval_run_store", _run_store_factory)
    monkeypatch.setattr(tasks_module, "get_retrieval_eval_catalog_store", _catalog_store_factory)


@pytest.fixture
def delayed(monkeypatch):
    """Capture the dispatch instead of hitting a real engine."""
    calls: list[str] = []

    async def _capture(input, **kwargs):
        calls.append(input.run_id)

    monkeypatch.setattr(tasks_module.run_retrieval_eval_run_task, "aio_run_no_wait", _capture)
    return calls


async def _seed(session_factory, *, cases: list[tuple[str, str, list[str]]]) -> str:
    async with session_factory() as session:
        store = PostgresRetrievalEvalCatalogStore(session)
        suite = RetrievalEvalSuite(name="ds")
        await store.create_suite(
            suite,
            [
                RetrievalEvalCaseRow(suite_id="", case_id=cid, query=q, relevant_chunk_ids=labels)
                for cid, q, labels in cases
            ],
        )
        return suite.id


async def _make_run(session_factory, suite_id: str, **kwargs) -> RetrievalEvalRun:
    async with session_factory() as session:
        store = PostgresRetrievalEvalRunStore(session)
        return await store.create_run(RetrievalEvalRun(suite_id=suite_id, **kwargs))


def _stub_retriever(monkeypatch, mapping: dict[str, list[str]], *, seen=None):
    async def _fake(query, *, settings=None, principal_ids=None):
        if seen is not None:
            seen.append(settings)
        return mapping.get(query, [])

    monkeypatch.setattr(tasks_module, "default_search_retriever", _fake)


class TestRunExecution:
    async def test_persists_a_result_per_scored_case_and_finalizes(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        suite_id = await _seed(
            sqlite_session_factory,
            cases=[("c1", "q1", ["hit"]), ("c2", "q2", ["miss"])],
        )
        run = await _make_run(sqlite_session_factory, suite_id, k_values=[1])
        # c1's label is retrieved at rank 1; c2's never comes back.
        _stub_retriever(monkeypatch, {"q1": ["hit", "other"], "q2": ["nope"]})

        await tasks_module._run_retrieval_eval(run.id)

        async with sqlite_session_factory() as session:
            store = PostgresRetrievalEvalRunStore(session)
            results = await store.results_for_run(run.id)
            finished = await store.get_run(run.id)

        assert {r.case_id for r in results} == {"c1", "c2"}
        by_case = {r.case_id: r for r in results}
        assert by_case["c1"].retrieved == ["hit", "other"]
        assert by_case["c1"].metrics["recall@1"] == 1.0
        assert by_case["c2"].metrics["recall@1"] == 0.0

        assert finished.status == "DONE"
        assert finished.scored_count == 2
        assert finished.skipped_count == 0
        assert finished.total_count == 2
        assert finished.aggregate["mrr"] == 0.5  # 1.0 for c1, 0.0 for c2

    async def test_unlabelled_cases_are_skipped_not_scored_zero(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        suite_id = await _seed(
            sqlite_session_factory, cases=[("c1", "q1", ["hit"]), ("c2", "q2", [])]
        )
        run = await _make_run(sqlite_session_factory, suite_id, k_values=[1])
        _stub_retriever(monkeypatch, {"q1": ["hit"]})

        await tasks_module._run_retrieval_eval(run.id)

        async with sqlite_session_factory() as session:
            store = PostgresRetrievalEvalRunStore(session)
            results = await store.results_for_run(run.id)
            finished = await store.get_run(run.id)

        assert [r.case_id for r in results] == ["c1"]
        assert finished.scored_count == 1
        assert finished.skipped_count == 1
        # The unlabelled case doesn't drag the mean down.
        assert finished.aggregate["mrr"] == 1.0

    async def test_case_ids_subset_limits_the_run(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        suite_id = await _seed(
            sqlite_session_factory, cases=[("c1", "q1", ["a"]), ("c2", "q2", ["b"])]
        )
        run = await _make_run(sqlite_session_factory, suite_id, case_ids=["c2"], k_values=[1])
        _stub_retriever(monkeypatch, {"q1": ["a"], "q2": ["b"]})

        await tasks_module._run_retrieval_eval(run.id)

        async with sqlite_session_factory() as session:
            results = await PostgresRetrievalEvalRunStore(session).results_for_run(run.id)
        assert [r.case_id for r in results] == ["c2"]

    async def test_config_overrides_reach_the_retriever(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        """The A/B seam: a run's config snapshot must be applied over the live
        settings and handed to the retriever, or flipping a flag measures nothing."""
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        run = await _make_run(
            sqlite_session_factory,
            suite_id,
            config={"query_expansion_enabled": False, "retrieval_dense_limit": 3},
            k_values=[1],
        )
        seen: list = []
        _stub_retriever(monkeypatch, {"q1": ["a"]}, seen=seen)

        await tasks_module._run_retrieval_eval(run.id)

        assert len(seen) == 1
        assert seen[0].query_expansion_enabled is False
        assert seen[0].retrieval_dense_limit == 3

    async def test_retriever_failure_marks_run_error(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        run = await _make_run(sqlite_session_factory, suite_id)

        async def _boom(query, *, settings=None, principal_ids=None):
            raise RuntimeError("retrieval down")

        monkeypatch.setattr(tasks_module, "default_search_retriever", _boom)

        await tasks_module._run_retrieval_eval(run.id)  # must not raise

        async with sqlite_session_factory() as session:
            finished = await PostgresRetrievalEvalRunStore(session).get_run(run.id)
        assert finished.status == "ERROR"
        assert finished.ended_at is not None

    async def test_missing_run_is_a_noop(self, patch_task_stores):
        await tasks_module._run_retrieval_eval("nope")  # must not raise

    async def test_rerun_is_idempotent_per_case(
        self, sqlite_session_factory, patch_task_stores, monkeypatch
    ):
        """A redelivered run task (task_acks_late) overwrites its own rows
        instead of duplicating them."""
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        run = await _make_run(sqlite_session_factory, suite_id, k_values=[1])
        _stub_retriever(monkeypatch, {"q1": ["a"]})

        await tasks_module._run_retrieval_eval(run.id)
        await tasks_module._run_retrieval_eval(run.id)

        async with sqlite_session_factory() as session:
            results = await PostgresRetrievalEvalRunStore(session).results_for_run(run.id)
        assert len(results) == 1


class TestReconcile:
    async def test_stale_running_run_is_resubmitted(
        self, sqlite_session_factory, patch_task_stores, delayed
    ):
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        stale = await _make_run(
            sqlite_session_factory,
            suite_id,
            started_at=naive_utcnow()
            - tasks_module.RETRIEVAL_EVAL_RUN_STALE_AFTER
            - timedelta(minutes=1),
        )
        await _make_run(sqlite_session_factory, suite_id)  # fresh — not orphaned

        await tasks_module.reconcile_stale_retrieval_eval_runs()

        assert delayed == [stale.id]

    async def test_manual_reconcile_resubmits_a_running_run(
        self, sqlite_session_factory, patch_task_stores, delayed
    ):
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        run = await _make_run(sqlite_session_factory, suite_id)

        assert await tasks_module.reconcile_retrieval_eval_run(run.id) is True
        assert delayed == [run.id]

    async def test_manual_reconcile_skips_finished_or_missing_runs(
        self, sqlite_session_factory, patch_task_stores, delayed
    ):
        suite_id = await _seed(sqlite_session_factory, cases=[("c1", "q1", ["a"])])
        done = await _make_run(sqlite_session_factory, suite_id, status="DONE")

        assert await tasks_module.reconcile_retrieval_eval_run(done.id) is False
        assert await tasks_module.reconcile_retrieval_eval_run("nope") is False
        assert delayed == []
