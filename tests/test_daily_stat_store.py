"""Tests for `PostgresChatThreadStore.count_created_between` and
`PostgresDailyStatStore` — in-memory SQLite, no real Postgres, same rule
the rest of the storage-layer tests follow."""

from datetime import datetime

import pytest

from storages.postgres.models import DailyStat
from storages.postgres.store import PostgresChatThreadStore, PostgresDailyStatStore


@pytest.fixture
async def chat_threads(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresChatThreadStore(session)


@pytest.fixture
async def daily_stats(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresDailyStatStore(session)


class TestChatThreadCountCreatedBetween:
    async def test_counts_only_threads_within_range(self, chat_threads):
        await chat_threads.create_owner(thread_id="t-in", user_id=1)
        row = await chat_threads.get_owner("t-in")
        row.created_at = datetime(2026, 6, 1, 12, 0, 0)
        chat_threads._session.add(row)
        await chat_threads._session.commit()

        await chat_threads.create_owner(thread_id="t-out", user_id=1)
        out_row = await chat_threads.get_owner("t-out")
        out_row.created_at = datetime(2026, 6, 2, 0, 0, 1)
        chat_threads._session.add(out_row)
        await chat_threads._session.commit()

        count = await chat_threads.count_created_between(
            created_after=datetime(2026, 6, 1, 0, 0, 0),
            created_before=datetime(2026, 6, 2, 0, 0, 0),
        )
        assert count == 1

    async def test_no_threads_in_range_returns_zero(self, chat_threads):
        count = await chat_threads.count_created_between(
            created_after=datetime(2099, 1, 1),
            created_before=datetime(2099, 1, 2),
        )
        assert count == 0


class TestDailyStatStore:
    async def test_upsert_inserts_new_row(self, daily_stats):
        stat = DailyStat(
            date="20260601",
            total_input_tokens=100,
            total_output_tokens=20,
            total_cost_usd=0.002,
            total_threads_created=2,
            total_sessions_created=3,
            models=[{"id": "openrouter:openai/gpt-4o", "provider": "openrouter"}],
        )
        await daily_stats.upsert(stat)

        row = await daily_stats.get("20260601")
        assert row.total_input_tokens == 100
        assert row.total_sessions_created == 3
        assert row.models == [{"id": "openrouter:openai/gpt-4o", "provider": "openrouter"}]

    async def test_upsert_overwrites_existing_row(self, daily_stats):
        await daily_stats.upsert(DailyStat(date="20260601", total_input_tokens=100))
        await daily_stats.upsert(DailyStat(date="20260601", total_input_tokens=250))

        row = await daily_stats.get("20260601")
        assert row.total_input_tokens == 250

    async def test_get_missing_day_returns_none(self, daily_stats):
        assert await daily_stats.get("20990101") is None
