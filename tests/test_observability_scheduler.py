"""Unit tests for `observability.scheduler`: the two-phase
claim-then-complete `JobCheckpointStore` flow that lets the backend process
self-schedule trace archival (ADR 0010) — runs once at startup (catch-up)
and on a poll loop, can't double-run if raced across instances, and
self-heals a failed run after its staleness window instead of stalling
until the next calendar day."""

from contextlib import asynccontextmanager
from datetime import date, timedelta

from observability import scheduler
from pkg.utils import naive_utcnow


class _FakeCheckpointStore:
    """In-memory stand-in for `storages.interface.JobCheckpointStore` — same
    claim/steal/complete semantics as `PostgresJobCheckpointStore`, no real
    Postgres in tests."""

    def __init__(self) -> None:
        self._claimed_at: dict[tuple[str, date], object] = {}
        self._completed: set[tuple[str, date]] = set()

    async def claim_daily_run(self, name: str, run_date: date, *, stale_after: timedelta) -> bool:
        key = (name, run_date)
        now = naive_utcnow()
        if key not in self._claimed_at:
            self._claimed_at[key] = now
            return True
        if key in self._completed:
            return False
        if now - self._claimed_at[key] >= stale_after:
            self._claimed_at[key] = now
            return True
        return False

    async def mark_completed(self, name: str, run_date: date) -> None:
        self._completed.add((name, run_date))


def _patch_checkpoint_store(monkeypatch, store: _FakeCheckpointStore) -> None:
    @asynccontextmanager
    async def _get_checkpoint_store():
        yield store

    monkeypatch.setattr(scheduler, "get_job_checkpoint_store", _get_checkpoint_store)


def _fake_archiver(monkeypatch, calls: list, *, raises: bool = False):
    async def _fake_archive_old_traces():
        calls.append("ran")
        if raises:
            raise RuntimeError("boom")
        return ([], [])

    monkeypatch.setattr(scheduler, "archive_old_traces", _fake_archive_old_traces)


async def test_run_if_due_runs_and_completes_when_never_claimed(monkeypatch):
    store = _FakeCheckpointStore()
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is True
    assert calls == ["ran"]
    assert ("archive_trace", naive_utcnow().date()) in store._completed


async def test_run_if_due_skips_when_already_completed_today(monkeypatch):
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    await store.claim_daily_run("archive_trace", today, stale_after=timedelta(hours=1))
    await store.mark_completed("archive_trace", today)
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is False
    assert calls == []


async def test_run_if_due_skips_a_fresh_in_progress_claim(monkeypatch):
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    await store.claim_daily_run("archive_trace", today, stale_after=timedelta(hours=1))
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls)

    ran = await scheduler.run_if_due()

    assert ran is False
    assert calls == []


async def test_failed_run_leaves_claim_incomplete_and_is_not_marked_done(monkeypatch):
    store = _FakeCheckpointStore()
    _patch_checkpoint_store(monkeypatch, store)
    calls = []
    _fake_archiver(monkeypatch, calls, raises=True)

    try:
        await scheduler.run_if_due()
    except RuntimeError:
        pass

    assert calls == ["ran"]
    assert ("archive_trace", naive_utcnow().date()) not in store._completed


async def test_stale_incomplete_claim_can_be_stolen_and_retried():
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    stale_after = timedelta(seconds=0)  # anything is immediately "stale" for this test

    first = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)
    second = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)

    assert first is True
    assert second is True  # never completed + past stale_after -> stealable


async def test_concurrent_fresh_claims_for_the_same_day_only_one_wins():
    store = _FakeCheckpointStore()
    today = naive_utcnow().date()
    stale_after = timedelta(hours=1)

    first = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)
    second = await store.claim_daily_run("archive_trace", today, stale_after=stale_after)

    assert first is True
    assert second is False


def _fake_daily_stats_computer(monkeypatch, calls: list, *, raises: bool = False):
    async def _fake_compute(day):
        calls.append(day)
        if raises:
            raise RuntimeError("boom")

    monkeypatch.setattr(scheduler, "compute_and_store_daily_stats", _fake_compute)


class TestRunDailyStatsIfDue:
    """`run_daily_stats_if_due` — same two-phase claim as `run_if_due`, plus
    its own backfill: each run re-checks the trailing
    `_DAILY_STATS_BACKFILL_DAYS` window so a multi-day outage self-heals in
    one call instead of only ever computing "yesterday"."""

    async def test_computes_yesterday_when_never_claimed(self, monkeypatch):
        store = _FakeCheckpointStore()
        _patch_checkpoint_store(monkeypatch, store)
        calls = []
        _fake_daily_stats_computer(monkeypatch, calls)

        computed = await scheduler.run_daily_stats_if_due()

        yesterday = naive_utcnow().date() - timedelta(days=1)
        assert computed[-1] == yesterday
        assert calls[-1] == yesterday
        assert ("daily_stats", yesterday) in store._completed

    async def test_skips_days_already_completed(self, monkeypatch):
        store = _FakeCheckpointStore()
        yesterday = naive_utcnow().date() - timedelta(days=1)
        await store.claim_daily_run("daily_stats", yesterday, stale_after=timedelta(hours=1))
        await store.mark_completed("daily_stats", yesterday)
        _patch_checkpoint_store(monkeypatch, store)
        calls = []
        _fake_daily_stats_computer(monkeypatch, calls)

        computed = await scheduler.run_daily_stats_if_due()

        assert yesterday not in computed
        assert yesterday not in calls

    async def test_backfills_a_gap_left_by_a_missed_run(self, monkeypatch):
        store = _FakeCheckpointStore()
        yesterday = naive_utcnow().date() - timedelta(days=1)
        three_days_ago = yesterday - timedelta(days=2)
        # Simulate day-before-yesterday and two-days-ago already done, but a
        # gap at three_days_ago (e.g. Beat was down that day) never ran.
        for day in (yesterday - timedelta(days=1), yesterday):
            await store.claim_daily_run("daily_stats", day, stale_after=timedelta(hours=1))
            await store.mark_completed("daily_stats", day)
        _patch_checkpoint_store(monkeypatch, store)
        calls = []
        _fake_daily_stats_computer(monkeypatch, calls)

        computed = await scheduler.run_daily_stats_if_due()

        assert three_days_ago in computed
        assert three_days_ago in calls
        assert yesterday not in computed  # already completed, skipped

    async def test_failed_computation_leaves_that_day_incomplete(self, monkeypatch):
        # The loop runs oldest-to-newest across the backfill window, so a
        # computer that always raises fails on the very first (oldest) day
        # it tries — the exception propagates immediately rather than
        # continuing to later days.
        store = _FakeCheckpointStore()
        _patch_checkpoint_store(monkeypatch, store)
        calls = []
        _fake_daily_stats_computer(monkeypatch, calls, raises=True)

        try:
            await scheduler.run_daily_stats_if_due()
        except RuntimeError:
            pass

        oldest_day = (
            naive_utcnow().date()
            - timedelta(days=1)
            - timedelta(days=scheduler._DAILY_STATS_BACKFILL_DAYS - 1)
        )
        assert calls == [oldest_day]
        assert ("daily_stats", oldest_day) not in store._completed
