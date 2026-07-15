"""Tests for PostgresEvalCatalogStore / PostgresEvalRunStore — in-memory
SQLite, no real Postgres, same rule the rest of the storage-layer tests
follow."""

from datetime import timedelta

import pytest

from pkg.utils import naive_utcnow
from storages.postgres.models import (
    EvalCaseResult,
    EvalCaseRow,
    EvalRun,
    EvalSuite,
)
from storages.postgres.store import PostgresEvalCatalogStore, PostgresEvalRunStore


@pytest.fixture
async def catalog(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresEvalCatalogStore(session)


@pytest.fixture
async def runs(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresEvalRunStore(session)


def _case(case_id: str, *, chash: str = "h1") -> EvalCaseRow:
    return EvalCaseRow(
        suite_id="",  # set by upsert_suite
        case_id=case_id,
        task="CHAT",
        question=f"question {case_id}",
        expected_answer="5",
        criteria=["tool_was_called", "answer_correct"],
        content_hash=chash,
    )


class TestCatalogUpsert:
    async def test_creates_suite_with_cases(self, catalog):
        suite = EvalSuite(name="golden", description="seed", content_hash="v1")
        await catalog.upsert_suite(suite, [_case("a"), _case("b")])

        suites = await catalog.list_suites()
        assert [s.name for s in suites] == ["golden"]
        cases = await catalog.cases_for_suite(suites[0].id)
        assert {c.case_id for c in cases} == {"a", "b"}
        assert cases[0].criteria == ["tool_was_called", "answer_correct"]

    async def test_unchanged_hash_skips_rewrite(self, catalog):
        suite = EvalSuite(name="golden", content_hash="v1")
        await catalog.upsert_suite(suite, [_case("a")])
        first = (await catalog.list_suites())[0]

        # Same content_hash -> no-op; a differing case list must NOT be applied.
        await catalog.upsert_suite(
            EvalSuite(name="golden", content_hash="v1"), [_case("a"), _case("b")]
        )
        cases = await catalog.cases_for_suite(first.id)
        assert {c.case_id for c in cases} == {"a"}

    async def test_changed_hash_replaces_cases(self, catalog):
        await catalog.upsert_suite(EvalSuite(name="golden", content_hash="v1"), [_case("a")])
        suite_id = (await catalog.list_suites())[0].id

        await catalog.upsert_suite(
            EvalSuite(name="golden", description="updated", content_hash="v2"),
            [_case("b"), _case("c")],
        )
        suites = await catalog.list_suites()
        assert len(suites) == 1  # still one suite, updated in place
        assert suites[0].description == "updated"
        assert suites[0].id == suite_id  # identity preserved
        cases = await catalog.cases_for_suite(suite_id)
        assert {c.case_id for c in cases} == {"b", "c"}  # old case 'a' gone


class TestCreateAndDeleteSuite:
    async def test_create_suite_inserts_new_row(self, catalog):
        suite = EvalSuite(name="imported", description="from a file", content_hash="import:1")
        await catalog.create_suite(suite, [_case("a"), _case("b")])

        suites = await catalog.list_suites()
        assert [s.name for s in suites] == ["imported"]
        cases = await catalog.cases_for_suite(suites[0].id)
        assert {c.case_id for c in cases} == {"a", "b"}

    async def test_create_suite_does_not_touch_other_suites(self, catalog):
        await catalog.upsert_suite(EvalSuite(name="golden", content_hash="v1"), [_case("a")])
        await catalog.create_suite(
            EvalSuite(name="imported", content_hash="import:1"), [_case("b")]
        )

        suites = {s.name: s for s in await catalog.list_suites()}
        assert set(suites) == {"golden", "imported"}
        assert {c.case_id for c in await catalog.cases_for_suite(suites["golden"].id)} == {"a"}
        assert {c.case_id for c in await catalog.cases_for_suite(suites["imported"].id)} == {"b"}

    async def test_delete_suite_removes_suite_and_cases(self, catalog):
        await catalog.create_suite(
            EvalSuite(name="imported", content_hash="import:1"), [_case("a")]
        )
        suite_id = (await catalog.list_suites())[0].id

        deleted = await catalog.delete_suite(suite_id)
        assert deleted is True
        assert await catalog.list_suites() == []
        assert await catalog.cases_for_suite(suite_id) == []

    async def test_delete_missing_suite_returns_false(self, catalog):
        assert await catalog.delete_suite("does-not-exist") is False


class TestEvalRuns:
    async def test_run_lifecycle_and_results(self, runs):
        run = await runs.create_run(
            EvalRun(suite_id="s-1", triggered_by=1, model="openrouter:openai/gpt-4o")
        )
        assert run.status == "RUNNING"

        await runs.add_result(
            EvalCaseResult(
                run_id=run.id,
                case_id="a",
                passed=True,
                scores={"answer_correct": 1.0},
                provider="openrouter",
                model="openrouter:openai/gpt-4o",
                duration_ms=1200.0,
            )
        )
        await runs.add_result(
            EvalCaseResult(run_id=run.id, case_id="b", passed=False, scores={"answer_correct": 0.0})
        )
        await runs.finish_run(
            run.id,
            status="DONE",
            passed_count=1,
            total_count=2,
            criterion_means={"answer_correct": 0.5},
            ended_at=naive_utcnow(),
        )

        finished = await runs.get_run(run.id)
        assert finished.status == "DONE"
        assert finished.passed_count == 1
        assert finished.total_count == 2
        assert finished.criterion_means == {"answer_correct": 0.5}

        results = await runs.results_for_run(run.id)
        assert {r.case_id: r.passed for r in results} == {"a": True, "b": False}

    async def test_list_runs_filters_by_suite_and_paginates(self, runs):
        await runs.create_run(EvalRun(suite_id="s-1"))
        await runs.create_run(EvalRun(suite_id="s-1"))
        await runs.create_run(EvalRun(suite_id="s-2"))

        rows, has_more = await runs.list_runs(suite_id="s-1", limit=1, offset=0)
        assert len(rows) == 1
        assert has_more is True
        assert all(r.suite_id == "s-1" for r in rows)

    async def test_finish_missing_run_is_noop(self, runs):
        await runs.finish_run(
            "nope",
            status="DONE",
            passed_count=0,
            total_count=0,
            criterion_means={},
            ended_at=naive_utcnow(),
        )


class TestCaseStatusesForSuite:
    async def test_returns_latest_result_per_case(self, runs):
        now = naive_utcnow()
        run1 = await runs.create_run(EvalRun(suite_id="s-1", started_at=now))
        await runs.add_result(EvalCaseResult(run_id=run1.id, case_id="a", passed=False, scores={}))
        await runs.finish_run(
            run1.id, status="DONE", passed_count=0, total_count=1, criterion_means={}, ended_at=now
        )

        run2 = await runs.create_run(EvalRun(suite_id="s-1", started_at=now + timedelta(seconds=1)))
        await runs.add_result(EvalCaseResult(run_id=run2.id, case_id="a", passed=True, scores={}))
        await runs.finish_run(
            run2.id, status="DONE", passed_count=1, total_count=1, criterion_means={}, ended_at=now
        )

        statuses = await runs.case_statuses_for_suite("s-1")
        assert statuses.by_case_id["a"].latest_result.passed is True
        assert statuses.by_case_id["a"].latest_run.id == run2.id

    async def test_running_run_with_case_ids_marks_only_those(self, runs):
        run = await runs.create_run(EvalRun(suite_id="s-1", status="RUNNING", case_ids=["a"]))
        statuses = await runs.case_statuses_for_suite("s-1")
        assert statuses.universal_running_since is None
        assert statuses.running_case_started_at == {"a": run.started_at}

    async def test_running_run_without_case_ids_marks_universal(self, runs):
        run = await runs.create_run(EvalRun(suite_id="s-1", status="RUNNING", case_ids=None))
        statuses = await runs.case_statuses_for_suite("s-1")
        assert statuses.universal_running_since == run.started_at

    async def test_scoped_to_suite(self, runs):
        run = await runs.create_run(EvalRun(suite_id="s-1", status="DONE"))
        await runs.add_result(EvalCaseResult(run_id=run.id, case_id="a", passed=True, scores={}))
        await runs.create_run(EvalRun(suite_id="s-2", status="RUNNING", case_ids=None))

        statuses = await runs.case_statuses_for_suite("s-1")
        assert statuses.universal_running_since is None
        assert "a" in statuses.by_case_id

    async def test_stale_universal_run_started_before_a_fresher_completed_rerun(self, runs):
        # Regression: an orphaned "run all" that never finishes must not
        # permanently mask a case that was individually rerun (and completed)
        # after that stale run started.
        now = naive_utcnow()
        stale_run = await runs.create_run(
            EvalRun(suite_id="s-1", status="RUNNING", case_ids=None, started_at=now)
        )
        fresh_run = await runs.create_run(
            EvalRun(
                suite_id="s-1", status="DONE", case_ids=["a"], started_at=now + timedelta(minutes=1)
            )
        )
        await runs.add_result(
            EvalCaseResult(run_id=fresh_run.id, case_id="a", passed=True, scores={})
        )

        statuses = await runs.case_statuses_for_suite("s-1")
        assert statuses.universal_running_since == stale_run.started_at
        assert statuses.by_case_id["a"].latest_run.id == fresh_run.id


class TestHistoryForCase:
    async def test_returns_pairs_ordered_newest_first(self, runs):
        now = naive_utcnow()
        run1 = await runs.create_run(EvalRun(suite_id="s-1", started_at=now))
        await runs.add_result(EvalCaseResult(run_id=run1.id, case_id="a", passed=True, scores={}))
        run2 = await runs.create_run(EvalRun(suite_id="s-1", started_at=now + timedelta(seconds=1)))
        await runs.add_result(EvalCaseResult(run_id=run2.id, case_id="a", passed=False, scores={}))

        pairs = await runs.history_for_case("s-1", "a")
        assert [run.id for run, _ in pairs] == [run2.id, run1.id]

    async def test_empty_for_unknown_case(self, runs):
        await runs.create_run(EvalRun(suite_id="s-1", status="DONE"))
        assert await runs.history_for_case("s-1", "never-run") == []

    async def test_scoped_to_suite(self, runs):
        run = await runs.create_run(EvalRun(suite_id="s-1", status="DONE"))
        await runs.add_result(EvalCaseResult(run_id=run.id, case_id="a", passed=True, scores={}))
        other_run = await runs.create_run(EvalRun(suite_id="s-2", status="DONE"))
        await runs.add_result(
            EvalCaseResult(run_id=other_run.id, case_id="a", passed=True, scores={})
        )

        pairs = await runs.history_for_case("s-1", "a")
        assert [run.id for run, _ in pairs] == [run.id]

    async def test_running_run_with_no_result_yet_appears_as_pending(self, runs):
        # A just-triggered run has no EvalCaseResult until its case finishes —
        # it must still show up immediately as a pending (result=None) entry.
        run = await runs.create_run(EvalRun(suite_id="s-1", status="RUNNING", case_ids=None))

        pairs = await runs.history_for_case("s-1", "a")
        assert [(r.id, result) for r, result in pairs] == [(run.id, None)]

    async def test_running_run_scoped_to_its_case_ids(self, runs):
        await runs.create_run(EvalRun(suite_id="s-1", status="RUNNING", case_ids=["b"]))
        assert await runs.history_for_case("s-1", "a") == []

    async def test_running_run_not_duplicated_once_its_case_has_a_result(self, runs):
        run = await runs.create_run(EvalRun(suite_id="s-1", status="RUNNING", case_ids=None))
        await runs.add_result(EvalCaseResult(run_id=run.id, case_id="a", passed=True, scores={}))

        pairs = await runs.history_for_case("s-1", "a")
        assert len(pairs) == 1
        assert pairs[0][1] is not None
        assert pairs[0][1].passed is True
