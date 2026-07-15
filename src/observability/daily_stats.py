"""Computes and persists one `daily_stats` rollup row per UTC day —
total input/output tokens, total cost, threads/sessions created, and a
per-`"provider:model"` token/cost breakdown — from `trace_spans`/
`trace_sessions`/`chat_thread_owners`. Exists so a dashboard can read one
row for "yesterday" instead of re-aggregating trace partitions that may
since have been archived (ADR 0010).

Standalone, same rule as `observability.archive`/`otel`: no tutor-domain
import, depends only on `storages`. Self-scheduled via
`observability.scheduler.run_daily_stats_if_due` — see that module's
docstring for the two-phase claim + backfill mechanism.
"""

from datetime import date, datetime, timedelta

from pkg.utils import naive_utcnow
from storages.postgres.models import DailyStat
from storages.providers import (
    get_chat_thread_store_bg,
    get_daily_stat_store,
    get_session_store,
    get_trace_store,
)


async def compute_and_store_daily_stats(day: date) -> DailyStat:
    """Aggregates every trace span/session/thread timestamped in `[day
    00:00, day+1 00:00)` UTC and upserts the result into `daily_stats`,
    keyed on `day.strftime("%Y%m%d")`. Idempotent — safe to call again for
    an already-computed day (e.g. a stolen stale checkpoint claim
    re-running it)."""
    day_start = datetime.combine(day, datetime.min.time())
    day_end = day_start + timedelta(days=1)

    async with get_trace_store() as trace_store:
        token_agg = await trace_store.aggregate_tokens_for_range(
            started_after=day_start, started_before=day_end
        )
    async with get_session_store() as session_store:
        sessions_created = await session_store.count_created_between(
            started_after=day_start, started_before=day_end
        )
    async with get_chat_thread_store_bg() as thread_store:
        threads_created = await thread_store.count_created_between(
            created_after=day_start, created_before=day_end
        )

    stat = DailyStat(
        date=day.strftime("%Y%m%d"),
        total_input_tokens=token_agg["total_input_tokens"],
        total_output_tokens=token_agg["total_output_tokens"],
        total_cost_usd=token_agg["total_cost_usd"],
        total_threads_created=threads_created,
        total_sessions_created=sessions_created,
        models=token_agg["models"],
        updated_at=naive_utcnow(),
    )
    async with get_daily_stat_store() as store:
        await store.upsert(stat)
    return stat
