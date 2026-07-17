"""Shared test-data builders, so the DB-backed tests don't each re-spell the
same boilerplate row."""

from pkg.utils import uuid7
from storages import (
    DailyStat,
    LlmUsage,
    ScoreType,
    TraceScore,
    TraceSession,
    TraceSessionKind,
)


def make_trace_session(**overrides) -> TraceSession:
    fields = {"kind": TraceSessionKind.CHAT}
    fields.update(overrides)
    return TraceSession(**fields)


def make_llm_usage(*, session_id: str, **overrides) -> LlmUsage:
    # `LlmUsage.id` has no default (it's OTel's own span id in production,
    # set by `UsageSpanProcessor`) — tests that don't care just need a
    # unique value. Defaults describe a successful model attempt, since
    # that's what a row represents (the old FLOW_METHOD span kind is gone —
    # only model attempts land in `llm_usage` now).
    fields = {
        "id": uuid7(),
        "session_id": session_id,
        "model_id": "openai:gpt-4o",
        "provider": "openai",
        "outcome": "success",
    }
    fields.update(overrides)
    return LlmUsage(**fields)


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
