"""Hatchet cron schedule for the canary health check, registered on the shared
client (same embedded worker as `evals.tasks`/`observability.tasks`, see
`orchestrator.client`).

Unlike the daily stats/drift jobs, the canary check isn't a once-per-day
claim — it runs every tick and reads the current state, because its whole
point is to react quickly to a bad rollout. It's safe to run redundantly: the
verdict is edge-triggered on the experiment's `RUNNING → terminal` status
change (`experiments.canary`), so a second racing worker simply finds nothing
left to decide.
"""

import logging
from datetime import timedelta


from experiments.canary import evaluate_canaries
from orchestrator import Context, EmptyModel, hatchet

logger = logging.getLogger(__name__)

# Must comfortably finish inside the 15-minute cron interval so ticks can't
# pile up on each other.
_EXECUTION_TIMEOUT = timedelta(minutes=5)


@hatchet.task(
    name="canary-check",
    on_crons=["*/15 * * * *"],
    execution_timeout=_EXECUTION_TIMEOUT,
)
async def run_canary_check(input: EmptyModel, ctx: Context) -> None:
    summaries = await evaluate_canaries()
    logger.info("canary check: %s", summaries)
