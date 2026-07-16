"""Shared test-data builders, so the DB-backed tests don't each re-spell the
same boilerplate row."""

from pkg.utils import uuid7
from storages import (
    DailyStat,
    ScoreType,
    SpanKind,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
)


def make_trace_session(**overrides) -> TraceSession:
    fields = {"kind": TraceSessionKind.CHAT}
    fields.update(overrides)
    return TraceSession(**fields)


def make_trace_span(*, session_id: str, **overrides) -> TraceSpan:
    # `TraceSpan.id` has no default (it's OTel's own span id in production,
    # set by `_span_to_row`) — tests that don't care about parent/child
    # linkage just need a unique value here.
    fields = {
        "id": uuid7(),
        "session_id": session_id,
        "name": "flow_method",
        "kind": SpanKind.FLOW_METHOD,
    }
    fields.update(overrides)
    return TraceSpan(**fields)


def make_trace_score(*, session_id: str, **overrides) -> TraceScore:
    fields = {
        "session_id": session_id,
        "name": "cost_usd",
        "data_type": ScoreType.NUMERIC,
        "value_num": 0.01,
    }
    fields.update(overrides)
    return TraceScore(**fields)


def make_daily_stat(*, date: str, **overrides) -> DailyStat:
    """A `DailyStat` rollup row with sensible defaults — `date` (`YYYYMMDD`)
    is required since it's the primary key and every test cares about it."""
    fields = {
        "date": date,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "total_threads_created": 0,
        "total_sessions_created": 0,
        "models": [],
    }
    fields.update(overrides)
    return DailyStat(**fields)
