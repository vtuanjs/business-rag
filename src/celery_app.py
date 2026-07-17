"""Single shared Celery app + broker connection for every background job in
this repo — admin-triggered eval-run cases (`evals.tasks`) and the
scheduled trace-archive task (`observability.tasks`) both register their
tasks/beat-schedule entries onto this one app (via `include=`, imported
lazily by Celery itself, not eagerly here — avoids a circular import with
either task module importing this one back) instead of each running its own
`Celery(...)` instance, so `just up-app` needs exactly one worker container
(`celery -A celery_app worker -B`) rather than one per Celery-using package.

Standalone module — same footing as `settings.py`/`status.py`/
`task_type.py`/`tool_names.py` (`.claude/rules/architecture.md`), importable
from any layer: `evals` (tutor-domain) and `observability` (standalone)
both depend downward on it, never on each other through it.
"""

from celery import Celery

from storages.redis.settings import get_redis_settings

# Falls back to the docker-compose Redis `just up` starts (see
# storages.redis.settings.RedisSettings.url's doc comment) when REDIS_URL
# isn't set — the broker isn't optional once anything registered here is
# running (an admin-triggered eval run, or the scheduled trace archive).
_broker_url = get_redis_settings().url or "redis://localhost:6380/0"

celery_app = Celery(
    "ai_tutor",
    broker=_broker_url,
    include=[
        "evals.tasks",
        "evals.retrieval_tasks",
        "observability.tasks",
        "experiments.tasks",
        "feedback.tasks",
        "finetune.tasks",
    ],
)
celery_app.conf.update(
    # evals.tasks's durability reasoning (crash recovery via broker
    # redelivery) applies harmlessly to the trace-archive task too — it's
    # idempotent via `JobCheckpointStore`'s claim, so a redelivered retry
    # after a worker crash is a no-op or a safe re-claim, never a double-run.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_ignore_result=True,
    timezone="UTC",
    enable_utc=True,
)
