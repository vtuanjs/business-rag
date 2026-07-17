"""Durable, per-case execution of admin-triggered eval runs (`POST
/admin/evals/runs`, `api.admin`). One Hatchet task per `EvalCase` — not one
task for the whole run — so a crash costs at most the case in flight, never
the whole batch: `EvalRun`/`EvalCaseResult` (Postgres, via `storages`) are
the durable source of truth, not the orchestrator's own bookkeeping.

Hatchet reassigns a task whose worker dies, so that crash is covered by the
engine. `reconcile_stale_eval_runs` remains for the case the *engine* didn't
survive either: a still-`RUNNING` run older than `EVAL_RUN_STALE_AFTER` gets its
missing cases re-submitted, diffed against `EvalCaseResult` rows already
written — called once from the FastAPI lifespan on startup. Deliberately not
run on a recurring timer: recovering a run stuck *after* the app is already
up is left to `reconcile_eval_run`, an explicit, human-paced retry
(`POST /admin/evals/runs/{run_id}/reconcile`) rather than an unattended loop
that could re-queue live-model calls with no one watching. A dashboard for
triaging/retrying stuck runs is planned as the real fix for that gap.

Deliberately carries **no** rate limit and no concurrency key, unlike the
chat task on the same worker (ADR 0020): an eval run is an admin fanning out
a whole suite on purpose, and throttling it would only make a run someone is
watching take longer. The gateway's own per-model circuit breaker/fallback
is what absorbs the burst — the same reasoning `run_golden_set`'s
`DEFAULT_EVAL_CONCURRENCY` already documents.
"""

import logging
from datetime import timedelta

from pydantic import BaseModel

from evals.catalog import case_from_row
from evals.runner import EvalCase, run_golden_set, single_model_context, summarize
from orchestrator import Context, hatchet
from pkg.utils import naive_utcnow
from storages.interface import EvalCatalogStore, EvalRunStore
from storages.postgres.models import EvalCaseResult, EvalRun
from storages.providers import get_eval_catalog_store, get_eval_run_store

logger = logging.getLogger(__name__)

# A RUNNING EvalRun older than this with cases still missing a result is
# treated as orphaned (its worker/engine never came back) rather than
# merely slow — comfortably longer than any single case's live-model round
# trip, so a legitimate in-flight run is never mistaken for dead.
EVAL_RUN_STALE_AFTER = timedelta(minutes=15)

# A queued case may wait this long for a free worker slot before the engine
# gives up on it. Generous because a fanned-out suite legitimately queues:
# the default (5 minutes) would start failing cases as soon as a run is
# bigger than the worker's slot count.
_SCHEDULE_TIMEOUT = timedelta(hours=1)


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


class EvalCaseInput(BaseModel):
    """One case's task payload. `case_payload` stays a pre-serialized
    `EvalCase` JSON string rather than a nested model: `EvalCase` is the
    eval-authoring schema (`evals/case.py`), and pinning it into the task's
    wire contract would make every future field addition a queue-compat
    question. The task validates it back on the other side."""

    run_id: str
    total_count: int
    case_payload: str
    model: str | None = None
    judge_model: str | None = None


@hatchet.task(
    name="eval-case",
    input_validator=EvalCaseInput,
    # A case is one or more live model round trips plus judge calls; the SDK's
    # 60s default would kill legitimate work.
    execution_timeout=EVAL_RUN_STALE_AFTER,
    schedule_timeout=_SCHEDULE_TIMEOUT,
    # `_score_and_persist` already records a failed case as a FAILED result
    # rather than raising, so a retry here would only ever re-run a case that
    # deliberately swallowed its own error — and re-spend the tokens doing it.
    retries=0,
)
async def run_eval_case_task(input: EvalCaseInput, ctx: Context) -> None:
    case = EvalCase.model_validate_json(input.case_payload)
    await _score_and_persist(
        input.run_id,
        input.total_count,
        case,
        model=input.model,
        judge_model=input.judge_model,
    )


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
        await run_eval_case_task.aio_run_no_wait(
            EvalCaseInput(
                run_id=run.id,
                total_count=len(cases),
                case_payload=case.model_dump_json(),
                model=run.model,
                judge_model=run.judge_model,
            )
        )
    return len(missing)


async def reconcile_stale_eval_runs() -> None:
    """Called once from the FastAPI lifespan on startup. Covers the gap
    Hatchet's own worker-loss reassignment can't: that only helps when the
    *worker* dies and the engine survives to reschedule the task. If the
    engine itself didn't survive (e.g. the whole compose stack restarting
    together), an orphaned RUNNING run's missing cases are re-submitted here
    instead."""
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
    restarting an engine that was down) instead of waiting for the next app
    restart. Returns the number of cases resubmitted; 0 if the run doesn't
    exist, isn't RUNNING, or has nothing missing."""
    async with get_eval_run_store() as run_store, get_eval_catalog_store() as catalog_store:
        run = await run_store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return 0
        return await _resubmit_missing_cases(run, catalog_store, run_store)
