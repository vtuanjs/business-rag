"""Celery Beat schedule + entry point for the daily training-data harvest,
registered on the shared `celery_app` (see `celery_app.py`).

`harvest_all` is also the function the admin "harvest now" action
(`POST /admin/training-data/harvest`) and the FastAPI startup catch-up call.
It's idempotent (every write is a `dedupe_key` upsert), so running it from
Beat, a startup check, and an admin click on the same day just re-confirms the
same rows — no claim/lock needed.
"""

import logging

from celery.schedules import crontab

from agents.checkpointer import open_checkpointed_graph, thread_history
from celery_app import celery_app
from feedback.harvest import harvest_eval_passes, harvest_feedback
from pkg.utils import run_async
from storages.providers import (
    get_chat_feedback_store_bg,
    get_eval_catalog_store,
    get_eval_run_store,
    get_training_example_store,
)

logger = logging.getLogger(__name__)

celery_app.conf.beat_schedule = {
    **celery_app.conf.beat_schedule,
    "feedback-harvest-daily": {
        "task": "feedback.tasks.run_harvest",
        "schedule": crontab(hour=0, minute=30),
    },
}


async def harvest_all() -> dict[str, int]:
    """Run both harvest sources and return `{"feedback": n, "eval": n}`. Opens
    its own stores + a checkpointed graph (background context, no request
    session)."""
    async with open_checkpointed_graph() as graph:

        async def history_provider(thread_id: str):
            return await thread_history(graph, thread_id)

        async with (
            get_chat_feedback_store_bg() as feedback_store,
            get_training_example_store() as training_store,
        ):
            from_feedback = await harvest_feedback(
                feedback_store=feedback_store,
                training_store=training_store,
                history_provider=history_provider,
            )

    async with (
        get_eval_catalog_store() as eval_catalog_store,
        get_eval_run_store() as eval_run_store,
        get_training_example_store() as training_store,
    ):
        from_eval = await harvest_eval_passes(
            eval_catalog_store=eval_catalog_store,
            eval_run_store=eval_run_store,
            training_store=training_store,
        )

    return {"feedback": from_feedback, "eval": from_eval}


@celery_app.task(name="feedback.tasks.run_harvest")
def run_harvest() -> None:
    counts = run_async(harvest_all())
    logger.info("training-data harvest: %s", counts)
