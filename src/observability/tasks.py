"""Hatchet cron schedule for the self-scheduled daily jobs (daily-stats
rollup, drift detection), run by the same embedded worker as `evals.tasks`'s
eval-run task — `api.app`'s lifespan, in the backend process itself. There is
no separate worker container any more (ADR 0020); the engine owns the
schedule rather than a Beat sidecar, which is also what removes the "Beat is
the local stand-in for a k8s CronJob" caveat this module used to carry.

Registers on the *shared* client (`orchestrator.client`), not its own — see that
module's docstring for why one client lives in a standalone module rather
than either package importing the other's.

Both tasks call the `*_if_due` entry points (`observability.scheduler`), not
the underlying jobs directly: those are the same claim-then-complete entry
points `api.app`'s startup catch-up check uses, so a missed/failed cron fire
and a backend restart both self-heal through the identical,
`JobCheckpointStore`-backed mechanism rather than two different ones. That
claim also still matters under Hatchet: several backend replicas each embed
a worker, so a cron fire and a startup check can still race.

The trace-archive task that used to live here is gone with the archiver
itself (ADR 0021 supersedes ADR 0010): `trace_spans` no longer exists, and
`trace_scores`/`llm_usage` retention is now pg_partman's own partition drop,
which needs no application-side schedule.
"""

import logging
from datetime import timedelta


from orchestrator import Context, EmptyModel, hatchet
from observability.scheduler import run_daily_stats_if_due, run_drift_if_due

logger = logging.getLogger(__name__)

# Both jobs aggregate a bounded window of rows (daily-stats backfills at most
# the trailing 14 days; drift reads a 28-day window), so minutes, not the
# SDK's 60s default — but nowhere near an hour.
_EXECUTION_TIMEOUT = timedelta(minutes=30)


@hatchet.task(
    name="daily-stats",
    on_crons=["0 0 * * *"],
    execution_timeout=_EXECUTION_TIMEOUT,
)
async def run_daily_stats(input: EmptyModel, ctx: Context) -> None:
    computed = await run_daily_stats_if_due()
    logger.info("daily stats task: computed=%s", computed)


@hatchet.task(
    name="drift-detection",
    on_crons=["0 1 * * *"],
    execution_timeout=_EXECUTION_TIMEOUT,
)
async def run_drift_detection(input: EmptyModel, ctx: Context) -> None:
    ran = await run_drift_if_due()
    logger.info("drift detection task: ran=%s", ran)
