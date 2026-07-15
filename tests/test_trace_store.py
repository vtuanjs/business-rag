"""Tests for PostgresSessionStore / PostgresTraceStore — in-memory SQLite,
no real Postgres, same rule the rest of the storage-layer tests follow."""

from datetime import datetime

import pytest

from pkg.utils import naive_utcnow
from storages.postgres.models import (
    ScoreType,
    SpanKind,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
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


class TestSessionLifecycle:
    async def test_create_persists_and_defaults(self, sessions):
        row = await _new_session(sessions)
        assert row.id
        assert row.kind == TraceSessionKind.CHAT
        assert row.span_count == 0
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
        assert refetched.span_count == 3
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


class TestStampArchived:
    """`stamp_archived` — bulk-marks sessions archived by `started_at` range,
    the write path `observability.archive` (ADR 0010) uses after verifying a
    day's `trace_spans`/`trace_scores` partitions are safely exported."""

    async def test_stamps_only_sessions_within_range(self, sessions):
        in_range = await sessions.create(
            TraceSession(kind=TraceSessionKind.CHAT, started_at=datetime(2026, 6, 1, 12, 0, 0))
        )
        out_of_range = await sessions.create(
            TraceSession(kind=TraceSessionKind.CHAT, started_at=datetime(2026, 6, 2, 0, 0, 1))
        )

        stamped = await sessions.stamp_archived(
            started_after=datetime(2026, 6, 1, 0, 0, 0),
            started_before=datetime(2026, 6, 2, 0, 0, 0),
            archive_key="trace_archive/2026-06-01",
            archived_at=datetime(2026, 6, 5, 0, 0, 0),
        )
        assert stamped == 1

        refetched_in_range = await sessions.get(in_range.id)
        assert refetched_in_range.archived_at == datetime(2026, 6, 5, 0, 0, 0)
        assert refetched_in_range.archive_key == "trace_archive/2026-06-01"

        refetched_out_of_range = await sessions.get(out_of_range.id)
        assert refetched_out_of_range.archived_at is None
        assert refetched_out_of_range.archive_key is None

    async def test_no_sessions_in_range_returns_zero(self, sessions):
        stamped = await sessions.stamp_archived(
            started_after=datetime(2099, 1, 1),
            started_before=datetime(2099, 1, 2),
            archive_key="trace_archive/2099-01-01",
            archived_at=datetime(2099, 1, 2),
        )
        assert stamped == 0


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


class TestSpansAndScores:
    async def test_add_and_read_back_spans(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-model-attempt",
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="success",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                    duration_ms=850.0,
                ),
                TraceSpan(
                    id="span-chat-reply",
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                ),
            ]
        )
        rows = await traces.spans_for_session(session.id)
        assert {r.kind for r in rows} == {SpanKind.MODEL_ATTEMPT, SpanKind.FLOW_METHOD}
        attempt = next(r for r in rows if r.kind == SpanKind.MODEL_ATTEMPT)
        assert attempt.cost_usd == pytest.approx(0.002)
        assert attempt.attributes == {}

    async def test_add_empty_spans_is_noop(self, traces):
        await traces.add_spans([])  # must not raise or commit anything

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

    async def test_list_spans_flat_across_sessions_newest_first(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-a", session_id=a.id, name="chat_reply", kind=SpanKind.FLOW_METHOD
                ),
                TraceSpan(id="span-b", session_id=b.id, name="tool_call", kind=SpanKind.TOOL),
            ]
        )
        rows, has_more = await traces.list_spans(limit=10, offset=0)
        assert {r.session_id for r in rows} == {a.id, b.id}
        assert has_more is False

    async def test_list_spans_filters_by_kind(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-flow",
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                ),
                TraceSpan(
                    id="span-tool", session_id=session.id, name="tool_call", kind=SpanKind.TOOL
                ),
            ]
        )
        rows, _ = await traces.list_spans(kind=SpanKind.TOOL, limit=10, offset=0)
        assert len(rows) == 1
        assert rows[0].kind == SpanKind.TOOL

    async def test_list_spans_paginates(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id=f"span-{i}",
                    session_id=session.id,
                    name=f"span-{i}",
                    kind=SpanKind.FLOW_METHOD,
                )
                for i in range(3)
            ]
        )
        rows, has_more = await traces.list_spans(limit=2, offset=0)
        assert len(rows) == 2
        assert has_more is True

    async def test_thread_ids_for_sessions_maps_each_session_to_its_thread(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions, kind=TraceSessionKind.EVAL)

        result = await traces.thread_ids_for_sessions([a.id, b.id])
        assert result == {a.id: "t-1", b.id: "t-1"}

    async def test_thread_ids_for_sessions_empty_input_returns_empty_dict(self, traces):
        assert await traces.thread_ids_for_sessions([]) == {}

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

    async def test_aggregate_for_sessions_sums_cost_and_tokens_counts_all_spans(
        self, sessions, traces
    ):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-attempt-1",
                    session_id=session.id,
                    name="model_attempt",
                    kind=SpanKind.MODEL_ATTEMPT,
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                ),
                TraceSpan(
                    id="span-attempt-2",
                    session_id=session.id,
                    name="model_attempt",
                    kind=SpanKind.MODEL_ATTEMPT,
                    input_tokens=50,
                    output_tokens=10,
                    cost_usd=0.001,
                ),
                TraceSpan(
                    id="span-flow",
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                ),
            ]
        )

        aggregates = await traces.aggregate_for_sessions([session.id])

        agg = aggregates[session.id]
        assert agg["span_count"] == 3
        assert agg["total_cost_usd"] == pytest.approx(0.003)
        assert agg["total_tokens"] == 180

    async def test_aggregate_for_sessions_none_when_no_span_carries_a_value(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-flow",
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                )
            ]
        )

        aggregates = await traces.aggregate_for_sessions([session.id])

        agg = aggregates[session.id]
        assert agg["span_count"] == 1
        assert agg["total_cost_usd"] is None
        assert agg["total_tokens"] is None

    async def test_aggregate_for_sessions_scoped_to_requested_ids(self, sessions, traces):
        a = await _new_session(sessions)
        b = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-a", session_id=a.id, name="chat_reply", kind=SpanKind.FLOW_METHOD
                ),
                TraceSpan(
                    id="span-b", session_id=b.id, name="chat_reply", kind=SpanKind.FLOW_METHOD
                ),
            ]
        )

        aggregates = await traces.aggregate_for_sessions([a.id])

        assert set(aggregates) == {a.id}

    async def test_aggregate_for_sessions_empty_ids_returns_empty_dict(self, traces):
        assert await traces.aggregate_for_sessions([]) == {}


class TestAggregateTokensForRange:
    """`aggregate_tokens_for_range` — `observability.daily_stats`'s source
    query for one UTC day's token/cost totals, overall and per model."""

    async def test_sums_overall_and_breaks_down_by_model(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-a",
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="success",
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.002,
                    started_at=datetime(2026, 6, 1, 5, 0, 0),
                ),
                TraceSpan(
                    id="span-a2",
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    outcome="failure",
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    started_at=datetime(2026, 6, 1, 5, 30, 0),
                ),
                TraceSpan(
                    id="span-b",
                    session_id=session.id,
                    name="groq:llama-3.1-8b",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="groq:llama-3.1-8b",
                    provider="groq",
                    outcome="success",
                    input_tokens=50,
                    output_tokens=10,
                    cost_usd=0.0,
                    started_at=datetime(2026, 6, 1, 6, 0, 0),
                ),
                TraceSpan(
                    id="span-c",
                    session_id=session.id,
                    name="chat_reply",
                    kind=SpanKind.FLOW_METHOD,
                    started_at=datetime(2026, 6, 1, 7, 0, 0),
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

    async def test_excludes_spans_outside_range(self, sessions, traces):
        session = await _new_session(sessions)
        await traces.add_spans(
            [
                TraceSpan(
                    id="span-in",
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
                    input_tokens=10,
                    output_tokens=5,
                    cost_usd=0.001,
                    started_at=datetime(2026, 6, 1, 12, 0, 0),
                ),
                TraceSpan(
                    id="span-out",
                    session_id=session.id,
                    name="openrouter:openai/gpt-4o",
                    kind=SpanKind.MODEL_ATTEMPT,
                    model_id="openrouter:openai/gpt-4o",
                    provider="openrouter",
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

    async def test_no_spans_in_range_returns_zeros(self, traces):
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
