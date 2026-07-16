"""Drift detection: the metric-judging logic (pure) and the full
recent-vs-baseline computation over seeded trace data. In-memory SQLite; the
background context-manager providers are pointed at that engine."""

from datetime import date, datetime

import pytest

from observability.drift import METRIC_SPECS, MetricSpec, compute_drift, evaluate_metric
from storages import SpanKind, TraceSpan
from storages.postgres import PostgresDriftReportStore, PostgresTraceStore


def test_evaluate_metric_relative_thresholds():
    spec_high = MetricSpec("cost", "higher_is_worse", rel_threshold=0.3)
    assert evaluate_metric(spec_high, 2.0, 1.0)["breached"] is True
    assert evaluate_metric(spec_high, 1.1, 1.0)["breached"] is False

    spec_low = MetricSpec("quality", "lower_is_worse", rel_threshold=0.15)
    assert evaluate_metric(spec_low, 0.5, 1.0)["breached"] is True
    assert evaluate_metric(spec_low, 0.95, 1.0)["breached"] is False


def test_evaluate_metric_absolute_thresholds():
    spec = MetricSpec("error_rate", "higher_is_worse", abs_threshold=0.05)
    assert evaluate_metric(spec, 0.2, 0.1)["breached"] is True
    assert evaluate_metric(spec, 0.12, 0.1)["breached"] is False


def test_evaluate_metric_missing_values_never_breach():
    spec = MetricSpec("x", "higher_is_worse", rel_threshold=0.1)
    assert evaluate_metric(spec, None, 1.0)["breached"] is False
    assert evaluate_metric(spec, 1.0, None)["breached"] is False
    assert evaluate_metric(spec, 1.0, 0.0)["breached"] is False  # can't divide by zero


def test_metric_specs_cover_expected_signals():
    names = {s.name for s in METRIC_SPECS}
    assert {"retrieval_confidence", "error_rate", "p95_latency_ms", "feedback_down_rate"} <= names


def _span(span_id: str, when: datetime, outcome: str) -> TraceSpan:
    return TraceSpan(
        id=span_id,
        session_id=f"sess-{span_id}",
        name="attempt",
        kind=SpanKind.MODEL_ATTEMPT,
        model_id="openai:gpt-4o",
        provider="openai",
        outcome=outcome,
        cost_usd=0.001,
        duration_ms=100.0,
        started_at=when,
    )


async def test_compute_drift_flags_error_rate_spike(sqlite_session_factory, monkeypatch):
    monkeypatch.setattr("storages.providers.new_session_factory", lambda: sqlite_session_factory)
    async with sqlite_session_factory() as session:
        trace_store = PostgresTraceStore(session)
        # Baseline window (all healthy), recent window (all failing).
        baseline = [_span(f"b{i}", datetime(2026, 1, 5, 12), "success") for i in range(5)]
        recent = [_span(f"r{i}", datetime(2026, 1, 14, 12), "failure") for i in range(5)]
        await trace_store.add_spans(baseline + recent)

    report = await compute_drift(date(2026, 1, 15))
    assert report.date == "20260115"
    assert report.any_breach is True
    error_metric = next(m for m in report.metrics if m["name"] == "error_rate")
    assert error_metric["breached"] is True
    assert error_metric["recent"] == pytest.approx(1.0)
    assert error_metric["baseline"] == pytest.approx(0.0)

    # Persisted and readable.
    async with sqlite_session_factory() as session:
        stored = await PostgresDriftReportStore(session).get("20260115")
        assert stored is not None and stored.any_breach is True


async def test_compute_drift_no_data_no_breach(sqlite_session_factory, monkeypatch):
    monkeypatch.setattr("storages.providers.new_session_factory", lambda: sqlite_session_factory)
    report = await compute_drift(date(2026, 1, 15))
    assert report.any_breach is False
    assert all(m["recent"] is None for m in report.metrics)
