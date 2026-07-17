"""Durable execution of admin-triggered retrieval-eval runs (`POST
/admin/retrieval-evals/runs`, `api.admin`).

**One Hatchet task per run**, deliberately unlike `evals.tasks`' one-task-per-case
fan-out. That fan-out exists because an answer-quality case is a slow,
rate-limited *live-model* call worth isolating individually. A retrieval case is
CPU-bound (embed → SQL → one cross-encoder pass) with no external rate limit, and
`evals.retrieval.run_retrieval_evals` already does bounded-concurrency fan-out
inside one coroutine — so splitting it across workers would only contend the
process-lifetime cross-encoder and fragment the per-run settings snapshot the A/B
faithfulness depends on. Crash recovery is therefore at *run* granularity, which
is cheap: re-running a retrieval set costs CPU, not model spend.

Hatchet reassigns a task whose worker dies mid-run; `add_result` is idempotent
on `(run_id, case_id)`, so a reassigned run overwrites its own rows rather than
duplicating them. `reconcile_stale_retrieval_eval_runs` covers the engine itself
not surviving — called once from the FastAPI lifespan on startup, same shape and
reasoning as `evals.tasks.reconcile_stale_eval_runs`.

Like `evals.tasks`, deliberately unthrottled: no rate limit, no concurrency key
(ADR 0020).
"""

import logging
from datetime import timedelta

from pydantic import BaseModel

from evals.retrieval import (
    RetrievalEvalCase,
    RetrievalRunConfig,
    default_search_retriever,
    run_retrieval_evals,
)
from evals.retrieval_metrics import DEFAULT_K_VALUES
from orchestrator import Context, hatchet
from pkg.utils import naive_utcnow
from settings import get_settings
from storages.postgres.models import RetrievalEvalCaseResult
from storages.providers import get_retrieval_eval_catalog_store, get_retrieval_eval_run_store

logger = logging.getLogger(__name__)

# A RUNNING RetrievalEvalRun older than this is treated as orphaned rather than
# merely slow. Generous relative to `evals.tasks.EVAL_RUN_STALE_AFTER`: a whole
# retrieval set runs under one task, and a large labelled set on a CPU-bound
# cross-encoder legitimately takes a while.
RETRIEVAL_EVAL_RUN_STALE_AFTER = timedelta(minutes=60)

# Page size for the `list_runs` scan the startup sweep does — bounded rather
# than unpaged, same reasoning as `evals.tasks._STALE_SCAN_LIMIT`.
_STALE_SCAN_LIMIT = 200

# How long a queued run may wait for a free worker slot, same reasoning as
# `evals.tasks._SCHEDULE_TIMEOUT`.
_SCHEDULE_TIMEOUT = timedelta(hours=1)


def _settings_for(config: dict):
    """The live settings with this run's overrides applied — the seam that makes
    a run an A/B rather than a re-run. Unknown/None fields are already excluded
    by `RetrievalRunConfig.overrides`."""
    overrides = RetrievalRunConfig.model_validate(config or {}).overrides()
    return get_settings().model_copy(update=overrides)


async def _run_retrieval_eval(run_id: str) -> None:
    async with get_retrieval_eval_run_store() as run_store:
        run = await run_store.get_run(run_id)
        if run is None:
            logger.warning("retrieval eval run %s not found", run_id)
            return
        suite_id, config, case_ids = run.suite_id, run.config, run.case_ids
        k_values = tuple(run.k_values) if run.k_values else DEFAULT_K_VALUES

    async with get_retrieval_eval_catalog_store() as catalog_store:
        rows = await catalog_store.cases_for_suite(suite_id)
    cases = [
        RetrievalEvalCase(
            id=row.case_id, query=row.query, relevant_chunk_ids=list(row.relevant_chunk_ids)
        )
        for row in rows
    ]
    if case_ids is not None:
        wanted = set(case_ids)
        cases = [case for case in cases if case.id in wanted]

    try:
        settings = _settings_for(config)

        async def _retrieve(query: str) -> list[str]:
            return await default_search_retriever(query, settings=settings)

        report = await run_retrieval_evals(cases, retrieve=_retrieve, k_values=k_values)
    except Exception as exc:  # noqa: BLE001 — a broken run must be recorded, never left RUNNING forever
        logger.exception("retrieval eval run %s failed", run_id)
        async with get_retrieval_eval_run_store() as run_store:
            await run_store.finish_run(
                run_id,
                status="ERROR",
                aggregate={},
                scored_count=0,
                skipped_count=0,
                total_count=len(cases),
                ended_at=naive_utcnow(),
            )
        logger.error("retrieval eval run %s marked ERROR: %s", run_id, exc)
        return

    async with get_retrieval_eval_run_store() as run_store:
        for result in report.results:
            await run_store.add_result(
                RetrievalEvalCaseResult(
                    run_id=run_id,
                    case_id=result.case_id,
                    query=result.query,
                    retrieved=list(result.retrieved),
                    metrics=result.metrics,
                )
            )
        await run_store.finish_run(
            run_id,
            status="DONE",
            aggregate=report.aggregate,
            scored_count=len(report.results),
            skipped_count=len(report.skipped),
            total_count=len(cases),
            ended_at=naive_utcnow(),
        )


class RetrievalEvalRunInput(BaseModel):
    run_id: str


@hatchet.task(
    name="retrieval-eval-run",
    input_validator=RetrievalEvalRunInput,
    # A whole run fans out internally over a labelled set — minutes of
    # cross-encoder work, not the SDK's 60s default.
    execution_timeout=RETRIEVAL_EVAL_RUN_STALE_AFTER,
    schedule_timeout=_SCHEDULE_TIMEOUT,
    # `_run_retrieval_eval` already marks its own run ERROR rather than
    # raising, so a retry would re-run a run that deliberately recorded a
    # failure.
    retries=0,
)
async def run_retrieval_eval_run_task(input: RetrievalEvalRunInput, ctx: Context) -> None:
    await _run_retrieval_eval(input.run_id)


async def reconcile_stale_retrieval_eval_runs() -> None:
    """Called once from the FastAPI lifespan on startup. Covers the gap
    Hatchet's own worker-loss reassignment can't: that only helps when the
    *worker* dies and the engine survives to reschedule. If the engine itself
    didn't survive, an orphaned RUNNING run's task is re-submitted here."""
    cutoff = naive_utcnow() - RETRIEVAL_EVAL_RUN_STALE_AFTER
    async with get_retrieval_eval_run_store() as run_store:
        stale_runs = await run_store.stale_running_runs(cutoff)
    for run in stale_runs:
        await run_retrieval_eval_run_task.aio_run_no_wait(RetrievalEvalRunInput(run_id=run.id))
        logger.warning("resubmitted stale retrieval eval run %s", run.id)


async def reconcile_retrieval_eval_run(run_id: str) -> bool:
    """Admin-triggered manual retry for a single run (`POST /admin/
    retrieval-evals/runs/{run_id}/reconcile`) — no staleness-age check, so an
    admin can recover a stuck run immediately (e.g. after restarting a downed
    engine) instead of waiting for the next app restart. Returns False if the run
    doesn't exist or isn't RUNNING."""
    async with get_retrieval_eval_run_store() as run_store:
        run = await run_store.get_run(run_id)
        if run is None or run.status != "RUNNING":
            return False
    await run_retrieval_eval_run_task.aio_run_no_wait(RetrievalEvalRunInput(run_id=run_id))
    return True
