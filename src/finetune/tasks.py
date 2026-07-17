"""Hatchet entry point for executing a fine-tune job, registered on the shared
client (see `orchestrator.client`).

On-demand only (no cron) — a job runs when an admin triggers it
(`POST /admin/finetune`), which enqueues `run_finetune_job_task(job_id)`. The
durable `FineTuneJob` row is the source of truth for status, not the
orchestrator's own bookkeeping, same as `evals.tasks`.
"""

import logging
from datetime import timedelta

from pydantic import BaseModel

from finetune.jobs import run_finetune_job
from orchestrator import Context, hatchet
from storages.providers import (
    get_finetune_job_store,
    get_object_store,
    get_training_example_store,
)

logger = logging.getLogger(__name__)

# Training is simulated today (ADR 0015) so this is generous rather than
# measured — a real provider-side fine-tune would run far longer than any
# in-process timeout should cover, and would want polling instead.
_EXECUTION_TIMEOUT = timedelta(hours=1)


async def _run(job_id: str) -> None:
    object_store = await get_object_store()
    async with (
        get_finetune_job_store() as job_store,
        get_training_example_store() as training_store,
    ):
        job = await run_finetune_job(
            job_id,
            job_store=job_store,
            training_store=training_store,
            object_store=object_store,
        )
    logger.info(
        "finetune job %s finished: status=%s model=%s",
        job_id,
        getattr(job, "status", None),
        getattr(job, "result_model_id", None),
    )


class FineTuneJobInput(BaseModel):
    job_id: str


@hatchet.task(
    name="finetune-job",
    input_validator=FineTuneJobInput,
    execution_timeout=_EXECUTION_TIMEOUT,
    # `run_finetune_job` records its own failure onto the durable FineTuneJob
    # row; a retry would restart training that already reported an outcome.
    retries=0,
)
async def run_finetune_job_task(input: FineTuneJobInput, ctx: Context) -> None:
    await _run(input.job_id)
