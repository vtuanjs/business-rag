"""Tests for PostgresSessionStore / PostgresTraceStore — in-memory SQLite,
no real Postgres, same rule the rest of the storage-layer tests follow.

Since ADR 0021 this store keeps only `llm_usage` (one row per model attempt)
and `trace_scores`; full span waterfalls live in Jaeger, so there is no
`add_spans`/`spans_for_session`/`list_spans` here any more.
"""

from datetime import datetime

import pytest

from pkg.utils import naive_utcnow
from storages.postgres.models import (
    LlmUsage,
    ScoreType,
    TraceScore,
    TraceSession,
    TraceSessionKind,
)
from storages.postgres.store import PostgresSessionStore, PostgresTraceStore


@pytest.fixture
async def sessions(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresSessionStore(session)


@pytest.fixture
async def traces(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresTraceStore(session)


async def _new_session(store, *, kind=TraceSessionKind.CHAT, user_id=7):
    return await store.create(
        TraceSession(kind=kind, user_id=user_id, thread_id="t-1", request_id="r-1")
    )


def _usage(session_id: str, **overrides) -> LlmUsage:
    fields = {
        "id": overrides.pop("id", None) or f"usage-{session_id}",
        "session_id": session_id,
        "model_id": "openrouter:openai/gpt-4o",
        "provider": "openrouter",
        "outcome": "success",
    }
    fields.update(overrides)
    return LlmUsage(**fields)


class TestSessionLifecycle:
    async def test_create_persists_and_defaults(self, sessions):
        row = await _new_session(sessions)
        assert row.id
        assert row.kind == TraceSessionKind.CHAT
        assert row.ended_at is None

    async def test_finish_denormalizes_rollups(self, sessions):
        row = await _new_session(sessions)
        await sessions.finish(
            row.id,
            ended_at=naive_utcnow(),
            total_cost_usd=0.0123,
            total_tokens=456,
            span_count=3,
        )
        refetched = await sessions.get(row.id)
        assert refetched.total_cost_usd == pytest.approx(0.0123)
        assert refetched.total_tokens == 456
        assert refetched.ended_at is not None

    async def test_finish_missing_session_is_noop(self, sessions):
        # Best-effort write path — a finish for an unknown id must not raise.
        await sessions.finish(
            "does-not-exist",
            ended_at=naive_utcnow(),
            total_cost_usd=None,
            total_tokens=None,
            span_count=0,
        )


class TestSessionList:
    async def test_filters_by_kind_and_paginates(self, sessions):
        await _new_session(sessions, kind=TraceSessionKind.CHAT)
        await _new_session(sessions, kind=TraceSessionKind.EVAL)
        await _new_session(sessions, kind=TraceSessionKind.EVAL)

        rows, has_more, total = await sessions.list(kind=TraceSessionKind.EVAL, limit=1, offset=0)

        assert len(rows) == 1
        assert has_more is True
        assert total == 2
        assert all(r.kind == TraceSessionKind.EVAL for r in rows)

    async def test_filters_by_user(self, sessions):
        await _new_session(sessions, user_id=1)
        await _new_session(sessions, user_id=2)

        rows, has_more, total = await sessions.list(user_id=2, limit=10, offset=0)

        assert [r.user_id for r in rows] == [2]
        assert has_more is False
        assert total == 1


class TestUsageAndScores:
    async def test_add_and_aggregate_usage(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_usage(
            [
                _usage(
                    session.id,
                    id="usage-1",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                    duration_ms=850.0,
                )
            ]
        )
        agg = (await traces.aggregate_for_sessions([session.id]))[session.id]
        assert agg["call_count"] == 1
        assert agg["total_cost_usd"] == pytest.approx(0.002)
        assert agg["total_tokens"] == 120

    async def test_add_empty_usage_is_noop(self, traces):
        await traces.add_usage([])  # must not raise or commit anything

    async def test_add_and_read_back_scores(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_scores(
            [
                TraceScore(
                    session_id=session.id,
                    name="cost_usd",
                    data_type=ScoreType.NUMERIC,
                    value_num=0.002,
                    comment="openrouter:openai/gpt-4o",
                ),
                TraceScore(
                    session_id=session.id,
                    name="router_degraded",
                    data_type=ScoreType.CATEGORICAL,
                    value_str="model_chain_exhausted",
                ),
            ]
        )
        rows = await traces.scores_for_session(session.id)
        assert {r.name for r in rows} == {"cost_usd", "router_degraded"}
        numeric = next(r for r in rows if r.name == "cost_usd")
        assert numeric.value_num == pytest.approx(0.002)

    async def test_scores_scoped_to_session(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions)
        await traces.add_scores(
            [
                TraceScore(
                    session_id=a.id, name="cost_usd", data_type=ScoreType.NUMERIC, value_num=1.0
                )
            ]
        )
        assert await traces.scores_for_session(b.id) == []

    async def test_aggregate_for_sessions_sums_cost_and_tokens(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_usage(
            [
                _usage(session.id, id="u1", input_tokens=100, output_tokens=20, cost_usd=0.002),
                _usage(session.id, id="u2", input_tokens=50, output_tokens=10, cost_usd=0.001),
            ]
        )

        agg = (await traces.aggregate_for_sessions([session.id]))[session.id]
        assert agg["call_count"] == 2
        assert agg["total_cost_usd"] == pytest.approx(0.003)
        assert agg["total_tokens"] == 180

    async def test_aggregate_for_sessions_none_when_no_row_carries_a_value(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_usage([_usage(session.id, id="u1")])  # no tokens/cost

        agg = (await traces.aggregate_for_sessions([session.id]))[session.id]
        assert agg["call_count"] == 1
        assert agg["total_cost_usd"] is None
        assert agg["total_tokens"] is None

    async def test_aggregate_for_sessions_scoped_to_requested_ids(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions)
        await traces.add_usage([_usage(a.id, id="ua"), _usage(b.id, id="ub")])

        aggregates = await traces.aggregate_for_sessions([a.id])
        assert set(aggregates) == {a.id}

    async def test_aggregate_for_sessions_empty_ids_returns_empty_dict(self, traces):
        assert await traces.aggregate_for_sessions([]) == {}


class TestAggregateTokensForRange:
    """`aggregate_tokens_for_range` — `observability.daily_stats`'s source
    query for one UTC day's token/cost totals, overall and per model."""

    async def test_sums_overall_and_breaks_down_by_model(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_usage(
            [
                _usage(
                    session.id,
                    id="u-a",
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="success",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                    started_at=datetime(2026, 6, 1, 5, 0, 0),
                ),
                _usage(
                    session.id,
                    id="u-a2",
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="failure",
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    started_at=datetime(2026, 6, 1, 5, 30, 0),
                ),
                _usage(
                    session.id,
                    id="u-b",
                    model_id="groq:llama-3.1-8b",
                    provider="groq",
                    outcome="success",
                    input_tokens=50,
                    output_tokens=10,
                    cost_usd=0.0,
                    started_at=datetime(2026, 6, 1, 6, 0, 0),
                ),
            ]
        )

        result = await traces.aggregate_tokens_for_range(
            started_after=datetime(2026, 6, 1, 0, 0, 0),
            started_before=datetime(2026, 6, 2, 0, 0, 0),
        )

        assert result["total_input_tokens"] == 150
        assert result["total_output_tokens"] == 30
        assert result["total_cost_usd"] == pytest.approx(0.002)
        models = {m["id"]: m for m in result["models"]}
        assert models["openrouter:openai/gpt-4o"] == {
            "id": "openrouter:openai/gpt-4o",
            "provider": "openrouter",
            "model": "openai/gpt-4o",
            "input_tokens": 100,
            "output_tokens": 20,
            "cost_usd": pytest.approx(0.002),
            "success_calls": 1,
            "error_calls": 1,
        }
        assert models["groq:llama-3.1-8b"]["input_tokens"] == 50
        assert models["groq:llama-3.1-8b"]["success_calls"] == 1
        assert models["groq:llama-3.1-8b"]["error_calls"] == 0

    async def test_excludes_rows_outside_range(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_usage(
            [
                _usage(
                    session.id,
                    id="u-in",
                    input_tokens=10,
                    output_tokens=5,
                    cost_usd=0.001,
                    started_at=datetime(2026, 6, 1, 12, 0, 0),
                ),
                _usage(
                    session.id,
                    id="u-out",
                    input_tokens=999,
                    output_tokens=999,
                    cost_usd=9.0,
                    started_at=datetime(2026, 6, 2, 0, 0, 1),
                ),
            ]
        )

        result = await traces.aggregate_tokens_for_range(
            started_after=datetime(2026, 6, 1, 0, 0, 0),
            started_before=datetime(2026, 6, 2, 0, 0, 0),
        )

        assert result["total_input_tokens"] == 10
        assert len(result["models"]) == 1

    async def test_no_rows_in_range_returns_zeros(self, traces):
        result = await traces.aggregate_tokens_for_range(
            started_after=datetime(2099, 1, 1),
            started_before=datetime(2099, 1, 2),
        )
        assert result == {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0,
            "models": [],
        }


class TestSessionCountCreatedBetween:
    async def test_counts_only_sessions_within_range(self, sessions):
        await sessions.create(
            TraceSession(kind=TraceSessionKind.CHAT, started_at=datetime(2026, 6, 1, 12, 0, 0))
        )
        await sessions.create(
            TraceSession(kind=TraceSessionKind.CHAT, started_at=datetime(2026, 6, 2, 0, 0, 1))
        )

        count = await sessions.count_created_between(
            started_after=datetime(2026, 6, 1, 0, 0, 0),
            started_before=datetime(2026, 6, 2, 0, 0, 0),
        )
        assert count == 1

    async def test_no_sessions_in_range_returns_zero(self, sessions):
        count = await sessions.count_created_between(
            started_after=datetime(2099, 1, 1),
            started_before=datetime(2099, 1, 2),
        )
        assert count == 0
