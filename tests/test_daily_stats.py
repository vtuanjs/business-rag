"""Unit tests for `observability.daily_stats.compute_and_store_daily_stats`
— the four storage calls it makes are faked (same monkeypatch-the-provider
shape as `tests/test_observability_scheduler.py`) so this exercises the
day-range math and the `DailyStat` it assembles, with no real Postgres."""

from contextlib import asynccontextmanager
from datetime import date, datetime

from observability import daily_stats


class _FakeTraceStore:
    def __init__(self, result):
        self._result = result
        self.calls = []

    async def aggregate_tokens_for_range(self, *, started_after, started_before):
        self.calls.append((started_after, started_before))
        return self._result


class _FakeSessionStore:
    def __init__(self, count):
        self._count = count
        self.calls = []

    async def count_created_between(self, *, started_after, started_before):
        self.calls.append((started_after, started_before))
        return self._count


class _FakeChatThreadStore:
    def __init__(self, count):
        self._count = count
        self.calls = []

    async def count_created_between(self, *, created_after, created_before):
        self.calls.append((created_after, created_before))
        return self._count


class _FakeDailyStatStore:
    def __init__(self):
        self.saved = None

    async def upsert(self, stat):
        self.saved = stat

    async def get(self, day):
        return self.saved if self.saved and self.saved.date == day else None


def _patch_providers(monkeypatch, *, trace_store, session_store, thread_store, stat_store):
    @asynccontextmanager
    async def _get_trace_store():
        yield trace_store

    @asynccontextmanager
    async def _get_session_store():
        yield session_store

    @asynccontextmanager
    async def _get_chat_thread_store_bg():
        yield thread_store

    @asynccontextmanager
    async def _get_daily_stat_store():
        yield stat_store

    monkeypatch.setattr(daily_stats, "get_trace_store", _get_trace_store)
    monkeypatch.setattr(daily_stats, "get_session_store", _get_session_store)
    monkeypatch.setattr(daily_stats, "get_chat_thread_store_bg", _get_chat_thread_store_bg)
    monkeypatch.setattr(daily_stats, "get_daily_stat_store", _get_daily_stat_store)


async def test_compute_and_store_daily_stats_assembles_and_persists_rollup(monkeypatch):
    token_result = {
        "total_input_tokens": 150,
        "total_output_tokens": 30,
        "total_cost_usd": 0.002,
        "models": [
            {
                "id": "openrouter:openai/gpt-4o",
                "provider": "openrouter",
                "model": "openai/gpt-4o",
                "input_tokens": 150,
                "output_tokens": 30,
                "cost_usd": 0.002,
            }
        ],
    }
    trace_store = _FakeTraceStore(token_result)
    session_store = _FakeSessionStore(3)
    thread_store = _FakeChatThreadStore(2)
    stat_store = _FakeDailyStatStore()
    _patch_providers(
        monkeypatch,
        trace_store=trace_store,
        session_store=session_store,
        thread_store=thread_store,
        stat_store=stat_store,
    )

    result = await daily_stats.compute_and_store_daily_stats(date(2026, 6, 1))

    assert result.date == "20260601"
    assert result.total_input_tokens == 150
    assert result.total_output_tokens == 30
    assert result.total_cost_usd == 0.002
    assert result.total_sessions_created == 3
    assert result.total_threads_created == 2
    assert result.models == token_result["models"]
    assert stat_store.saved is result

    day_start = datetime(2026, 6, 1, 0, 0, 0)
    day_end = datetime(2026, 6, 2, 0, 0, 0)
    assert trace_store.calls == [(day_start, day_end)]
    assert session_store.calls == [(day_start, day_end)]
    assert thread_store.calls == [(day_start, day_end)]


async def test_compute_and_store_daily_stats_zero_activity_day(monkeypatch):
    trace_store = _FakeTraceStore(
        {"total_input_tokens": 0, "total_output_tokens": 0, "total_cost_usd": 0, "models": []}
    )
    session_store = _FakeSessionStore(0)
    thread_store = _FakeChatThreadStore(0)
    stat_store = _FakeDailyStatStore()
    _patch_providers(
        monkeypatch,
        trace_store=trace_store,
        session_store=session_store,
        thread_store=thread_store,
        stat_store=stat_store,
    )

    result = await daily_stats.compute_and_store_daily_stats(date(2026, 6, 1))

    assert result.total_input_tokens == 0
    assert result.total_sessions_created == 0
    assert result.models == []
