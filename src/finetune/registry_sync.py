"""Re-register every succeeded fine-tuned model with the gateway at startup.

The gateway's fine-tuned registry (`ai_gateway.registry`) is process-local: a
model registered by the worker process that ran the training isn't known to the
API process, and neither survives a restart. The durable record is
`finetune_jobs` — so on startup the API (and any worker) replays every
`SUCCEEDED` job's registration from that table. This is what makes a
fine-tuned model's price/capabilities available process-wide and across
restarts, without persisting a second copy of the registry.
"""

import logging

from ai_gateway import register_finetuned_model
from finetune.jobs import spec_from_job
from storages import FineTuneJobStatus
from storages.providers import get_finetune_job_store

logger = logging.getLogger(__name__)

_MAX_JOBS = 1000


async def resync_finetuned_models() -> int:
    """Register every succeeded fine-tuned model found in `finetune_jobs`.
    Returns the count registered. Best-effort — logged and swallowed so a
    failure here never blocks startup."""
    try:
        async with get_finetune_job_store() as store:
            jobs, _, _ = await store.list_jobs(limit=_MAX_JOBS, offset=0)
    except Exception:
        logger.exception("failed to read finetune jobs for registry re-sync")
        return 0

    count = 0
    for job in jobs:
        if job.status != FineTuneJobStatus.SUCCEEDED:
            continue
        spec = spec_from_job(job)
        if spec is None:
            continue
        register_finetuned_model(spec)
        count += 1
    logger.info("re-registered %d fine-tuned model(s) with the gateway", count)
    return count
