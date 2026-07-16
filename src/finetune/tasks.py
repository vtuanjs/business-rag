"""Celery entry point for executing a fine-tune job, registered on the shared
`celery_app` (see `celery_app.py`).

On-demand only (no Beat schedule) — a job runs when an admin triggers it
(`POST /admin/finetune`), which enqueues `run_finetune_job_task(job_id)`. The
durable `FineTuneJob` row is the source of truth for status; the Celery result
backend is unused, same as `evals.tasks`.
"""

import logging

from celery_app import celery_app
from finetune.jobs import run_finetune_job
from pkg.utils import run_async
from storages.providers import (
    get_finetune_job_store,
    get_object_store,
    get_training_example_store,
)

logger = logging.getLogger(__name__)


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


@celery_app.task(name="finetune.tasks.run_finetune_job", acks_late=True)
def run_finetune_job_task(job_id: str) -> None:
    run_async(_run(job_id))
