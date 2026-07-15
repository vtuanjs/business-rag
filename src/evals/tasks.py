"""Durable, per-case execution of admin-triggered eval runs (`POST
/admin/evals/runs`, `api.admin`). One Celery task per `EvalCase` — not one
task for the whole run — so a crash costs at most the case in flight, never
the whole batch: `EvalRun`/`EvalCaseResult` (Postgres, via `storages`) are
the durable source of truth, not Celery's own result backend (unneeded here,
and its SQLAlchemy backend doesn't support `chord`/`group` reliably anyway).

`task_acks_late` + `task_reject_on_worker_lost` give crash recovery for the
common case (a worker process dies mid-case: the broker redelivers the
message to another worker). `reconcile_stale_eval_runs` covers the case the
broker itself doesn't survive (e.g. Redis without persistence restarting
empty): a still-`RUNNING` run older than `EVAL_RUN_STALE_AFTER` gets its
missing cases re-submitted, diffed against `EvalCaseResult` rows already
written — called once from the FastAPI lifespan on startup. Deliberately not
run on a recurring timer: recovering a run stuck *after* the app is already
up is left to `reconcile_eval_run`, an explicit, human-paced retry
(`POST /admin/evals/runs/{run_id}/reconcile`) rather than an unattended loop
that could re-queue live-model calls with no one watching. A dashboard for
triaging/retrying stuck runs is planned as the real fix for that gap.

`celery_app` (module-level `celery_app.celery_app`) is shared with
`observability.tasks`'s trace-archive task — one worker container runs
both, see `celery_app.py`'s docstring.
"""

import logging
from datetime import timedelta

from celery_app import celery_app
from evals.catalog import case_from_row
from evals.runner import EvalCase, run_golden_set, single_model_context, summarize
from pkg.utils import naive_utcnow, run_async
from storages.postgres.models import EvalCaseResult, EvalRun
from storages.interface import EvalCatalogStore, EvalRunStore
from storages.providers import get_eval_catalog_store, get_eval_run_store

logger = logging.getLogger(__name__)

# A RUNNING EvalRun older than this with cases still missing a result is
# treated as orphaned (its worker/broker never came back) rather than
# merely slow — comfortably longer than any single case's live-model round
# trip, so a legitimate in-flight run is never mistaken for dead.
EVAL_RUN_STALE_AFTER = timedelta(minutes=15)


async def _mark_case_running(run_id: str, case: EvalCase, session_id: str) -> None:
    # Written the instant the case's trace session opens, before it has
    # actually run — `passed=None` (pending) is what lets `/admin` show a
    # trace link for a still-running case instead of only once it finishes.
    # `add_result` upserts on (run_id, case_id), so `_score_and_persist`'s
    # later write with the real outcome replaces this row in place.
    async with get_eval_run_store() as store:
        await store.add_result(
            EvalCaseResult(run_id=run_id, case_id=case.id, session_id=session_id, passed=None)
        )


async def _score_and_persist(
    run_id: str, total_count: int, case: EvalCase, *, model: str | None, judge_model: str | None
) -> None:
    context = single_model_context(model) if model else None
    judge_chain = [judge_model] if judge_model else None
    try:
        results = await run_golden_set(
            [case],
            context=context,
            judge_model_chain=judge_chain,
            concurrency=1,
            eval_run_id=run_id,
            on_session_open=lambda c, session_id: _mark_case_running(run_id, c, session_id),
        )
        result = results[0]
        case_result = EvalCaseResult(
            run_id=run_id,
            case_id=result.case_id,
            session_id=result.session_id,
            passed=result.passed,
            scores=result.scores,
            provider=result.provider,
            model=result.model,
            duration_ms=result.duration_ms,
            notes=result.notes,
        )
    except Exception as exc:  # noqa: BLE001 — a broken case must be recorded as failed, never abort the run
        logger.exception("eval case %s (run %s) failed", case.id, run_id)
        case_result = EvalCaseResult(
            run_id=run_id, case_id=case.id, passed=False, notes=f"task failed: {exc}"
        )

    async with get_eval_run_store() as store:
        await store.add_result(case_result)
        rows = await store.results_for_run(run_id)
        # Pending placeholders (passed=None) written by `_mark_case_running`
        # can already account for every case in the run well before any of
        # them has actually finished — only count completed rows here, or
        # the run would self-finalize as DONE while cases are still in flight.
        completed = [r for r in rows if r.passed is not None]
        if len(completed) < total_count:
            return
        run = await store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return
        await store.finish_run(
            run_id,
            status="DONE",
            passed_count=sum(1 for r in completed if r.passed),
            total_count=len(completed),
            criterion_means=summarize(completed),
            ended_at=naive_utcnow(),
        )


@celery_app.task(name="evals.run_case")
def run_eval_case_task(
    run_id: str,
    total_count: int,
    case_payload: str,
    model: str | None = None,
    judge_model: str | None = None,
) -> None:
    case = EvalCase.model_validate_json(case_payload)
    run_async(_score_and_persist(run_id, total_count, case, model=model, judge_model=judge_model))


# Page size for the `list_runs` scan `reconcile_stale_eval_runs` does on
# startup — generous relative to how many runs are ever RUNNING at once, but
# bounded rather than unpaged.
_STALE_SCAN_LIMIT = 200


async def _resubmit_missing_cases(
    run: EvalRun, catalog_store: EvalCatalogStore, run_store: EvalRunStore
) -> int:
    """Diffs a RUNNING run's expected cases against its `EvalCaseResult` rows
    and re-queues whatever is missing. Shared by the startup sweep and the
    single-run manual reconcile — both just differ in which run(s) they call
    this for."""
    case_rows = await catalog_store.cases_for_suite(run.suite_id)
    cases = [case_from_row(row) for row in case_rows]
    if run.case_ids is not None:
        wanted = set(run.case_ids)
        cases = [case for case in cases if case.id in wanted]
    if not cases:
        return 0
    existing_ids = {result.case_id for result in await run_store.results_for_run(run.id)}
    missing = [case for case in cases if case.id not in existing_ids]
    for case in missing:
        run_eval_case_task.delay(
            run.id, len(cases), case.model_dump_json(), run.model, run.judge_model
        )
    return len(missing)


async def reconcile_stale_eval_runs() -> None:
    """Called once from the FastAPI lifespan on startup. Covers the gap
    `task_acks_late`/`task_reject_on_worker_lost` can't: those only help when
    the *worker* dies and the broker survives to redeliver the message. If
    the broker itself didn't survive (e.g. Redis without persistence, or the
    whole compose stack restarting together), an orphaned RUNNING run's
    missing cases are re-submitted here instead."""
    cutoff = naive_utcnow() - EVAL_RUN_STALE_AFTER
    async with get_eval_run_store() as run_store, get_eval_catalog_store() as catalog_store:
        rows, _ = await run_store.list_runs(limit=_STALE_SCAN_LIMIT, offset=0)
        stale_runs = [row for row in rows if row.status == "RUNNING" and row.started_at < cutoff]
        for run in stale_runs:
            resubmitted = await _resubmit_missing_cases(run, catalog_store, run_store)
            if resubmitted:
                logger.warning(
                    "resubmitted %d orphaned case(s) for stale eval run %s", resubmitted, run.id
                )


async def reconcile_eval_run(run_id: str) -> int:
    """Admin-triggered manual retry for a single run (`POST
    /admin/evals/runs/{run_id}/reconcile`) — same resubmit logic as
    `reconcile_stale_eval_runs`, scoped to one run and with no staleness-age
    check, so an admin can recover a stuck run immediately (e.g. after
    restarting a worker that was down) instead of waiting for the next app
    restart. Returns the number of cases resubmitted; 0 if the run doesn't
    exist, isn't RUNNING, or has nothing missing."""
    async with get_eval_run_store() as run_store, get_eval_catalog_store() as catalog_store:
        run = await run_store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return 0
        return await _resubmit_missing_cases(run, catalog_store, run_store)
