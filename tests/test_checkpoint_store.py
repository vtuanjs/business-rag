"""Tests for PostgresJobCheckpointStore — in-memory SQLite, no real Postgres,
same rule the rest of the storage-layer tests follow. Covers the two-phase
claim/steal/complete flow `observability.scheduler` relies on for ADR
0010's self-scheduled trace archival."""

from datetime import date, timedelta

import pytest

from storages.postgres.store import PostgresJobCheckpointStore


@pytest.fixture
async def checkpoints(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresJobCheckpointStore(session)


async def test_claim_daily_run_succeeds_when_never_claimed(checkpoints):
    claimed = await checkpoints.claim_daily_run(
        "archive_trace", date(2026, 6, 1), stale_after=timedelta(hours=1)
    )
    assert claimed is True


async def test_claim_daily_run_fails_when_freshly_claimed(checkpoints):
    await checkpoints.claim_daily_run(
        "archive_trace", date(2026, 6, 1), stale_after=timedelta(hours=1)
    )
    second = await checkpoints.claim_daily_run(
        "archive_trace", date(2026, 6, 1), stale_after=timedelta(hours=1)
    )
    assert second is False


async def test_claim_daily_run_fails_when_already_completed(checkpoints):
    day = date(2026, 6, 1)
    await checkpoints.claim_daily_run("archive_trace", day, stale_after=timedelta(seconds=0))
    await checkpoints.mark_completed("archive_trace", day)

    reclaimed = await checkpoints.claim_daily_run(
        "archive_trace", day, stale_after=timedelta(seconds=0)
    )
    assert reclaimed is False


async def test_stale_incomplete_claim_is_stealable(checkpoints):
    day = date(2026, 6, 1)
    await checkpoints.claim_daily_run("archive_trace", day, stale_after=timedelta(seconds=0))

    stolen = await checkpoints.claim_daily_run(
        "archive_trace", day, stale_after=timedelta(seconds=0)
    )
    assert stolen is True


async def test_different_run_dates_are_independent(checkpoints):
    first = await checkpoints.claim_daily_run(
        "archive_trace", date(2026, 6, 1), stale_after=timedelta(hours=1)
    )
    second = await checkpoints.claim_daily_run(
        "archive_trace", date(2026, 6, 2), stale_after=timedelta(hours=1)
    )
    assert first is True
    assert second is True


async def test_different_names_are_independent(checkpoints):
    day = date(2026, 6, 1)
    first = await checkpoints.claim_daily_run("archive_trace", day, stale_after=timedelta(hours=1))
    second = await checkpoints.claim_daily_run("other_job", day, stale_after=timedelta(hours=1))
    assert first is True
    assert second is True
