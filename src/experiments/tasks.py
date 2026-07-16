"""Celery Beat schedule for the canary health check, registered on the shared
`celery_app` (same worker container as `evals.tasks`/`observability.tasks`,
see `celery_app.py`).

Unlike the daily archive/stats jobs, the canary check isn't a once-per-day
claim — it runs every tick and reads the current state, because its whole
point is to react quickly to a bad rollout. It's safe to run redundantly: the
verdict is edge-triggered on the experiment's `RUNNING → terminal` status
change (`experiments.canary`), so a second racing worker simply finds nothing
left to decide.
"""

import logging

from celery.schedules import crontab

from celery_app import celery_app
from experiments.canary import evaluate_canaries
from pkg.utils import run_async

logger = logging.getLogger(__name__)

celery_app.conf.beat_schedule = {
    **celery_app.conf.beat_schedule,
    "canary-health-check": {
        "task": "experiments.tasks.run_canary_check",
        "schedule": crontab(minute="*/15"),
    },
}


@celery_app.task(name="experiments.tasks.run_canary_check")
def run_canary_check() -> None:
    summaries = run_async(evaluate_canaries())
    logger.info("canary check: %s", summaries)
