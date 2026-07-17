"""The claim-then-complete core of the self-scheduled daily jobs
(`daily_stats`, `drift`), shared by two independent triggers:

- **A Hatchet cron** (`observability/tasks.py`) fires daily — the actual
  recurring schedule, owned by the engine rather than a Beat sidecar
  (ADR 0020).
- **`api.app`'s `lifespan`** calls the same entry point once at backend
  startup — the catch-up check for "the engine (or this deployment) was
  down over a scheduled fire, so today's run never happened."

Both call the exact same function, so both get the exact same safety
property for free: each claims the day's run via
`JobCheckpointStore.claim_daily_run` (`storages.postgres.models.JobCheckpoint`)
rather than assuming its caller is the only thing that could ever trigger a
run. The claim is two-phase (claim, then complete only on success), which is
what makes this safe *and* self-healing under two failure modes at once:

- **Multiple triggers/instances** (the cron firing, a backend replica's
  startup check, or several backend replicas all starting around the same
  time — every replica now embeds a worker, so this is if anything more
  likely than before): the initial claim is an atomic `INSERT` on
  `JobCheckpoint`'s `(name, run_date)` primary key — a concurrent racing
  insert gets a unique-constraint violation, so only one caller ever wins
  the claim for a given day. Everyone else skips. No thundering herd, no
  duplicate runs at the same moment.
- **A crashed/failed run**: `mark_completed` is only called *after* the work
  returns successfully. A claim that's never completed (the process crashed,
  or the call raised) becomes stealable by the next caller once
  `_STALE_AFTER` has elapsed since it was claimed, via an atomic
  `UPDATE ... WHERE completed_at IS NULL AND claimed_at < cutoff`. The
  staleness window (rather than an immediate retry) is deliberate: an
  instant retry right after a failure is exactly the thundering-herd
  scenario multiple instances would otherwise hit simultaneously.

The trace-archive job this module was originally written for is gone with
the archiver itself (ADR 0021 supersedes ADR 0010) — `trace_spans` no longer
exists, and `llm_usage`/`trace_scores` retention is pg_partman's own
partition drop, which needs no application-side schedule.
"""

import logging
from datetime import date, timedelta

from observability.daily_stats import compute_and_store_daily_stats
from observability.drift import compute_drift
from pkg.utils import naive_utcnow
from storages.providers import get_job_checkpoint_store

logger = logging.getLogger(__name__)

_DAILY_STATS_CHECKPOINT_NAME = "daily_stats"
_DAILY_STATS_STALE_AFTER = timedelta(hours=1)
# Each run re-checks this many trailing UTC days (via `JobCheckpointStore`,
# same `(name, run_date)` claim) rather than only "yesterday" — an
# already-completed day's claim is rejected immediately (cheap no-op), so
# this is what lets a run recover every day missed during an outage (engine
# down, deployment down, ...) up to this window, not just the most recent
# one. A day older than this window that was never computed stays
# permanently missing — a bounded-backfill trade-off, and the reason
# TRACE_RETENTION_DAYS must stay comfortably wider than this.
_DAILY_STATS_BACKFILL_DAYS = 14


async def run_daily_stats_if_due() -> list[date]:
    """Computes `daily_stats` for every UTC day up to and including
    yesterday, within the last `_DAILY_STATS_BACKFILL_DAYS`, that isn't
    already claimed-and-in-progress or completed. Iterates oldest-to-newest
    so a multi-day outage backfills in order. Returns the list of days
    actually computed by this call (empty if everything in the window was
    already done)."""
    yesterday = naive_utcnow().date() - timedelta(days=1)
    computed: list[date] = []
    for offset in range(_DAILY_STATS_BACKFILL_DAYS - 1, -1, -1):
        day = yesterday - timedelta(days=offset)
        async with get_job_checkpoint_store() as store:
            claimed = await store.claim_daily_run(
                _DAILY_STATS_CHECKPOINT_NAME, day, stale_after=_DAILY_STATS_STALE_AFTER
            )
        if not claimed:
            continue
        await compute_and_store_daily_stats(day)
        async with get_job_checkpoint_store() as store:
            await store.mark_completed(_DAILY_STATS_CHECKPOINT_NAME, day)
        computed.append(day)
    return computed


_DRIFT_CHECKPOINT_NAME = "drift_detection"
_DRIFT_STALE_AFTER = timedelta(hours=1)


async def run_drift_if_due() -> bool:
    """Compute yesterday's drift report unless it's already claimed-and-in-
    progress or completed. Yesterday (not today) because the recent window
    should be a full set of complete UTC days. Returns whether it ran."""
    yesterday = naive_utcnow().date() - timedelta(days=1)
    async with get_job_checkpoint_store() as store:
        claimed = await store.claim_daily_run(
            _DRIFT_CHECKPOINT_NAME, yesterday, stale_after=_DRIFT_STALE_AFTER
        )
    if not claimed:
        return False
    await compute_drift(yesterday)
    async with get_job_checkpoint_store() as store:
        await store.mark_completed(_DRIFT_CHECKPOINT_NAME, yesterday)
    return True
