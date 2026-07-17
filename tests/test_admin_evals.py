"""API tests for the `/admin` eval surface (`api.admin`): suite
list, case list, the selectable-model list, triggering a run, and reading
run/result detail. Execution happens per-case as a Hatchet task
(`evals.tasks.run_eval_case_task`) rather than a single `BackgroundTasks`
call — `_inline_dispatch` below replaces the task's dispatch with a direct
`await` of its own body, so a triggered run is fully processed by the time
the POST response is asserted on, with no engine and no network. The runner
(`run_golden_set`) and the task's DB sink (`get_eval_run_store`) are
stubbed — no live model calls, no real Postgres, same rule the rest of the
suite follows."""

from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from api import admin as admin_module
from evals import tasks as tasks_module
from evals.runner import EvalResult
from pkg.utils import naive_utcnow
from storages.postgres.models import (
    EvalCaseResult,
    EvalCaseRow,
    EvalRun,
    EvalSuite,
    SyncedCriterion,
)
from storages.postgres.store import (
    PostgresCriteriaCatalogStore,
    PostgresEvalCatalogStore,
    PostgresEvalRunStore,
)


async def _seed_suite(session_factory, *, name="golden-set", case_ids=("case-1", "case-2")):
    async with session_factory() as session:
        store = PostgresEvalCatalogStore(session)
        suite = EvalSuite(name=name, description="test suite", content_hash="h1")
        case_rows = [
            EvalCaseRow(
                suite_id="",
                case_id=case_id,
                task="chat",
                question=f"question for {case_id}",
                expected_answer="42",
                criteria=["answer_not_in_hints"],
            )
            for case_id in case_ids
        ]
        await store.upsert_suite(suite, case_rows)
        return next(s for s in await store.list_suites() if s.name == name)


async def _seed_criteria(session_factory):
    async with session_factory() as session:
        store = PostgresCriteriaCatalogStore(session)
        await store.upsert_criterion(
            SyncedCriterion(
                id="tool_was_called",
                case_type="CODE_EVAL",
                description="The trajectory must include at least one tool call.",
                threshold=0.9,
            )
        )
        await store.upsert_criterion(
            SyncedCriterion(
                id="solution_correct",
                case_type="LLM_EVAL",
                description="The final answer and reasoning must be correct.",
                threshold=0.8,
            )
        )


@pytest.fixture(autouse=True)
def _inline_dispatch(monkeypatch):
    """Execute each case inline instead of enqueueing it on a real engine —
    no network in the test suite. Patched at `api.admin`'s import site (the
    dispatcher under test) and awaited directly, so the assertions still see
    a fully-processed run."""

    async def _run_inline(input, **kwargs):
        await tasks_module._score_and_persist(
            input.run_id,
            input.total_count,
            tasks_module.EvalCase.model_validate_json(input.case_payload),
            model=input.model,
            judge_model=input.judge_model,
        )

    monkeypatch.setattr(admin_module.run_eval_case_task, "aio_run_no_wait", _run_inline)


@pytest.fixture(autouse=True)
def _patch_task_run_store(monkeypatch, db_session_factory):
    """`run_eval_case_task` opens its own session via `get_eval_run_store` —
    not the FastAPI `Depends(get_session)` `db_session_factory` overrides.
    Point it at the same in-memory SQLite engine so a triggered run's write
    lands somewhere the test can read back."""

    @asynccontextmanager
    async def _factory():
        async with db_session_factory() as session:
            yield PostgresEvalRunStore(session)

    monkeypatch.setattr(tasks_module, "get_eval_run_store", _factory)


@pytest.fixture
def stub_run_golden_set(monkeypatch):
    """Replaces the live runner with a canned result per case — no model
    calls, deterministic pass/fail the tests can assert on."""
    calls = []

    async def _fake(
        cases,
        *,
        context=None,
        judge_model_chain=None,
        concurrency=5,
        eval_run_id=None,
        on_session_open=None,
    ):
        calls.append({"cases": list(cases), "context": context, "concurrency": concurrency})
        if on_session_open is not None:
            for case in cases:
                await on_session_open(case, f"session-{case.id}")
        return [
            EvalResult(
                case_id=case.id,
                passed=True,
                scores={"answer_not_in_hints": 1.0},
                provider="stub",
                model="stub:model",
                duration_ms=1.0,
            )
            for case in cases
        ]

    monkeypatch.setattr(tasks_module, "run_golden_set", _fake)
    return calls


class TestSuitesAndModels:
    async def test_list_eval_suites_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/evals/suites", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_eval_suites_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_suite(db_session_factory)
        response = await client.get("/admin/evals/suites", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        assert body[0]["name"] == "golden-set"

    async def test_list_eval_suite_cases_returns_rows(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.get(f"/admin/evals/suites/{suite.id}/cases", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert {row["case_id"] for row in body} == {"case-1", "case-2"}

    async def test_list_eval_suite_cases_missing_suite_404s(self, client, admin_headers):
        response = await client.get(
            "/admin/evals/suites/does-not-exist/cases", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_list_eval_models_returns_known_ids(self, client, admin_headers):
        response = await client.get("/admin/evals/models", headers=admin_headers)
        assert response.status_code == 200
        models = response.json()["models"]
        assert models  # settings always resolve at least the keyless Ollama fallback chain
        assert all(":" in model_id for model_id in models)

    async def test_list_criteria_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/evals/criteria", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_criteria_returns_synced_catalog(
        self, client, admin_headers, db_session_factory
    ):
        await _seed_criteria(db_session_factory)
        response = await client.get("/admin/evals/criteria", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert {row["name"] for row in body} == {"tool_was_called", "solution_correct"}
        assert all(row["description"] for row in body)
        by_name = {row["name"]: row for row in body}
        assert by_name["tool_was_called"]["case_type"] == "CODE_EVAL"
        assert by_name["solution_correct"]["case_type"] == "LLM_EVAL"
        assert by_name["tool_was_called"]["threshold"] == pytest.approx(0.9)


class TestTriggerRun:
    async def test_trigger_run_creates_and_completes(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers
        )
        assert response.status_code == 202
        run = response.json()
        assert run["suite_id"] == suite.id
        assert run["status"] == "RUNNING"
        # One `run_golden_set` call per case (one Celery task per case), not
        # one batched call for the whole suite.
        assert len(stub_run_golden_set) == 2
        assert all(len(call["cases"]) == 1 for call in stub_run_golden_set)
        assert {call["cases"][0].id for call in stub_run_golden_set} == {"case-1", "case-2"}

        detail = (await client.get(f"/admin/evals/runs/{run['id']}", headers=admin_headers)).json()
        assert detail["status"] == "DONE"
        assert detail["passed_count"] == 2
        assert detail["total_count"] == 2
        assert len(detail["results"]) == 2
        assert {r["case_id"] for r in detail["results"]} == {"case-1", "case-2"}

    async def test_trigger_run_pins_model_and_judge(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "model": "openrouter:openai/gpt-4o", "judge_model": "x:y"},
            headers=admin_headers,
        )
        run = response.json()
        assert run["model"] == "openrouter:openai/gpt-4o"
        assert run["judge_model"] == "x:y"
        assert stub_run_golden_set[0]["context"] is not None

    async def test_trigger_run_filters_case_ids(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "case_ids": ["case-1"]},
            headers=admin_headers,
        )
        assert response.status_code == 202
        assert [c.id for c in stub_run_golden_set[0]["cases"]] == ["case-1"]

    async def test_trigger_run_unknown_case_id_400s(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.post(
            "/admin/evals/runs",
            json={"suite_id": suite.id, "case_ids": ["not-a-case"]},
            headers=admin_headers,
        )
        assert response.status_code == 400
        assert stub_run_golden_set == []

    async def test_trigger_run_unknown_suite_404s(self, client, admin_headers, stub_run_golden_set):
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": "does-not-exist"}, headers=admin_headers
        )
        assert response.status_code == 404

    async def test_trigger_run_requires_admin(self, client, auth_headers):
        response = await client.post(
            "/admin/evals/runs", json={"suite_id": "whatever"}, headers=auth_headers
        )
        assert response.status_code == 403


class TestListRuns:
    async def test_list_eval_runs_returns_rows(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)

        response = await client.get("/admin/evals/runs", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 1
        assert body["items"][0]["suite_id"] == suite.id

    async def test_list_eval_runs_filters_by_suite(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite_a = await _seed_suite(db_session_factory, name="suite-a", case_ids=("a1",))
        suite_b = await _seed_suite(db_session_factory, name="suite-b", case_ids=("b1",))
        await client.post("/admin/evals/runs", json={"suite_id": suite_a.id}, headers=admin_headers)
        await client.post("/admin/evals/runs", json={"suite_id": suite_b.id}, headers=admin_headers)

        response = await client.get(
            f"/admin/evals/runs?suite_id={suite_b.id}", headers=admin_headers
        )
        body = response.json()
        assert [item["suite_id"] for item in body["items"]] == [suite_b.id]

    async def test_get_missing_run_404s(self, client, admin_headers):
        response = await client.get("/admin/evals/runs/does-not-exist", headers=admin_headers)
        assert response.status_code == 404


class TestCaseStatuses:
    async def test_never_run_cases_default_to_never_run(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        assert response.status_code == 200
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert body.keys() == {"case-1", "case-2"}
        assert all(c["status"] == "NEVER_RUN" for c in body.values())
        assert all(c["last_run_id"] is None for c in body.values())

    async def test_case_statuses_paginates(self, client, admin_headers, db_session_factory):
        suite = await _seed_suite(db_session_factory, case_ids=("case-1", "case-2", "case-3"))
        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses?limit=2&offset=0",
            headers=admin_headers,
        )
        body = response.json()
        assert len(body["items"]) == 2
        assert body["has_more"] is True

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses?limit=2&offset=2",
            headers=admin_headers,
        )
        body = response.json()
        assert len(body["items"]) == 1
        assert body["has_more"] is False

    async def test_completed_run_updates_status_to_passed(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert body["case-1"]["status"] == "PASSED"
        assert body["case-1"]["last_run_id"] is not None
        assert body["case-1"]["last_passed"] is True

    async def test_failed_result_shows_failed(
        self, client, admin_headers, db_session_factory, monkeypatch
    ):
        async def _fake_fail(
            cases,
            *,
            context=None,
            judge_model_chain=None,
            concurrency=5,
            eval_run_id=None,
            on_session_open=None,
        ):
            return [
                EvalResult(
                    case_id=case.id, passed=False, scores={}, provider="stub", model="stub:m"
                )
                for case in cases
            ]

        monkeypatch.setattr(tasks_module, "run_golden_set", _fake_fail)
        suite = await _seed_suite(db_session_factory)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert body["case-1"]["status"] == "FAILED"
        assert body["case-1"]["last_passed"] is False

    async def test_running_run_marks_only_its_case_ids_in_progress(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        async with db_session_factory() as session:
            await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=["case-1"])
            )

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert body["case-1"]["status"] == "RUNNING"
        assert body["case-2"]["status"] == "NEVER_RUN"

    async def test_running_run_without_case_ids_marks_all_in_progress(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        async with db_session_factory() as session:
            await PostgresEvalRunStore(session).create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=None)
            )

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert all(c["status"] == "RUNNING" for c in body.values())

    async def test_stale_universal_run_does_not_mask_a_fresher_completed_rerun(
        self, client, admin_headers, db_session_factory
    ):
        # Regression: an orphaned "run all" that never finishes must not
        # permanently show a case as "in progress" once that case has been
        # individually rerun (and completed) after the stale run started.
        suite = await _seed_suite(db_session_factory)
        now = naive_utcnow()
        async with db_session_factory() as session:
            store = PostgresEvalRunStore(session)
            await store.create_run(
                EvalRun(suite_id=suite.id, status="RUNNING", case_ids=None, started_at=now)
            )
            fresh_run = await store.create_run(
                EvalRun(
                    suite_id=suite.id,
                    status="DONE",
                    case_ids=["case-1"],
                    started_at=now + timedelta(minutes=1),
                )
            )
            await store.add_result(
                EvalCaseResult(run_id=fresh_run.id, case_id="case-1", passed=True, scores={})
            )

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/case-statuses", headers=admin_headers
        )
        body = {c["case_id"]: c for c in response.json()["items"]}
        assert body["case-1"]["status"] == "PASSED"
        # case-2 was never touched by the fresher rerun, so the stale
        # universal run still marks it in progress.
        assert body["case-2"]["status"] == "RUNNING"

    async def test_case_statuses_missing_suite_404s(self, client, admin_headers):
        response = await client.get(
            "/admin/evals/suites/does-not-exist/case-statuses", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_case_statuses_requires_admin(self, client, auth_headers):
        response = await client.get(
            "/admin/evals/suites/whatever/case-statuses", headers=auth_headers
        )
        assert response.status_code == 403


class TestCaseHistory:
    async def test_history_accumulates_across_runs(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)
        await client.post("/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers)

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/cases/case-1/history", headers=admin_headers
        )
        assert response.status_code == 200
        entries = response.json()["entries"]
        assert len(entries) == 2
        assert all(e["passed"] is True for e in entries)

    async def test_history_ordered_newest_first(
        self, client, admin_headers, db_session_factory, stub_run_golden_set
    ):
        suite = await _seed_suite(db_session_factory)
        first = (
            await client.post(
                "/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers
            )
        ).json()
        second = (
            await client.post(
                "/admin/evals/runs", json={"suite_id": suite.id}, headers=admin_headers
            )
        ).json()

        response = await client.get(
            f"/admin/evals/suites/{suite.id}/cases/case-1/history", headers=admin_headers
        )
        entries = response.json()["entries"]
        assert entries[0]["run_id"] == second["id"]
        assert entries[1]["run_id"] == first["id"]

    async def test_history_empty_for_never_run_case(
        self, client, admin_headers, db_session_factory
    ):
        suite = await _seed_suite(db_session_factory)
        response = await client.get(
            f"/admin/evals/suites/{suite.id}/cases/case-1/history", headers=admin_headers
        )
        assert response.status_code == 200
        assert response.json()["entries"] == []

    async def test_history_missing_suite_404s(self, client, admin_headers):
        response = await client.get(
            "/admin/evals/suites/does-not-exist/cases/case-1/history", headers=admin_headers
        )
        assert response.status_code == 404
