"""Drift detection: compare a recent window of production metrics against a
baseline window and flag when quality/cost/latency has moved enough to warrant
a look.

This is a *monitoring* job, not a gate — it never changes routing or blocks
traffic; it writes a `DriftReport` per UTC day and pages (`observability.
alerts`) when any metric breaches its threshold. It reuses the same signals
already flowing into the trace store (retrieval confidence, tool compliance,
error rate, latency, cost) plus thumbs-down rate, so it needs no new
instrumentation — only a second read of what's already recorded.

Standalone, same rule as the rest of `observability`: no business-domain
import; depends only on `storages`, `pkg`, and this package's own `alerts`.
Self-scheduled via `observability.scheduler.run_drift_if_due` — same
two-phase-claim shape as `daily_stats`.
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from observability.alerts import send_alert
from pkg.utils import naive_utcnow
from storages import DriftReport
from storages.providers import (
    get_chat_feedback_store_bg,
    get_drift_report_store,
    get_trace_store,
)

logger = logging.getLogger(__name__)

RECENT_WINDOW_DAYS = 7
BASELINE_WINDOW_DAYS = 21


@dataclass(frozen=True)
class MetricSpec:
    """How to read and judge one drift metric. `direction` is which way is
    *worse*; a `rel_threshold` judges proportional change (for open-ended
    metrics like latency/cost), an `abs_threshold` judges absolute change (for
    rates already in [0, 1] like error rate)."""

    name: str
    direction: str  # "higher_is_worse" | "lower_is_worse"
    rel_threshold: float | None = None
    abs_threshold: float | None = None


# The metric set. Thresholds are deliberately generous defaults — drift
# detection should fire on real regressions, not routine noise.
METRIC_SPECS = [
    MetricSpec("retrieval_confidence", "lower_is_worse", rel_threshold=0.15),
    MetricSpec("tool_compliance", "lower_is_worse", rel_threshold=0.15),
    MetricSpec("error_rate", "higher_is_worse", abs_threshold=0.05),
    MetricSpec("p95_latency_ms", "higher_is_worse", rel_threshold=0.5),
    MetricSpec("cost_per_attempt_usd", "higher_is_worse", rel_threshold=0.3),
    MetricSpec("feedback_down_rate", "higher_is_worse", abs_threshold=0.1),
]


def evaluate_metric(spec: MetricSpec, recent: float | None, baseline: float | None) -> dict:
    """Judge one metric's movement. A missing recent or baseline value (no
    data in that window) is reported but never counted as a breach — you can't
    detect drift against nothing."""
    breached = False
    drift_ratio: float | None = None
    delta: float | None = None
    if recent is not None and baseline is not None:
        delta = recent - baseline
        if spec.abs_threshold is not None:
            if spec.direction == "higher_is_worse":
                breached = delta > spec.abs_threshold
            else:
                breached = -delta > spec.abs_threshold
        elif spec.rel_threshold is not None and baseline != 0:
            drift_ratio = recent / baseline
            if spec.direction == "higher_is_worse":
                breached = drift_ratio > 1 + spec.rel_threshold
            else:
                breached = drift_ratio < 1 - spec.rel_threshold
    return {
        "name": spec.name,
        "recent": recent,
        "baseline": baseline,
        "delta": delta,
        "drift_ratio": drift_ratio,
        "threshold": spec.rel_threshold if spec.rel_threshold is not None else spec.abs_threshold,
        "direction": spec.direction,
        "breached": breached,
    }


async def _window_metrics(
    trace_store, feedback_store, *, start: datetime, end: datetime
) -> dict[str, float | None]:
    scores = await trace_store.aggregate_scores_for_range(started_after=start, started_before=end)
    latency = await trace_store.latency_stats_for_range(started_after=start, started_before=end)
    tokens = await trace_store.aggregate_tokens_for_range(started_after=start, started_before=end)
    feedback = await feedback_store.counts_by_rating(created_after=start, created_before=end)

    attempts = latency["count"]
    cost_per_attempt = (tokens["total_cost_usd"] / attempts) if attempts else None
    total_feedback = feedback["UP"] + feedback["DOWN"]
    down_rate = (feedback["DOWN"] / total_feedback) if total_feedback else None

    def score_mean(name: str) -> float | None:
        entry = scores.get(name)
        return entry["mean"] if entry else None

    return {
        "retrieval_confidence": score_mean("retrieval_confidence"),
        "tool_compliance": score_mean("tool_compliance"),
        "error_rate": latency["error_rate"] if attempts else None,
        "p95_latency_ms": latency["p95_duration_ms"] if attempts else None,
        "cost_per_attempt_usd": cost_per_attempt,
        "feedback_down_rate": down_rate,
    }


async def compute_drift(day: date) -> DriftReport:
    """Compute and persist the drift report for `day` — the recent window is
    the `RECENT_WINDOW_DAYS` ending on `day` (inclusive); the baseline is the
    `BASELINE_WINDOW_DAYS` immediately before that. Idempotent (upsert on the
    day). Pages via `drift_detected` when any metric breaches."""
    recent_end = datetime.combine(day, datetime.min.time()) + timedelta(days=1)
    recent_start = recent_end - timedelta(days=RECENT_WINDOW_DAYS)
    baseline_end = recent_start
    baseline_start = baseline_end - timedelta(days=BASELINE_WINDOW_DAYS)

    async with get_trace_store() as trace_store, get_chat_feedback_store_bg() as feedback_store:
        recent = await _window_metrics(
            trace_store, feedback_store, start=recent_start, end=recent_end
        )
        baseline = await _window_metrics(
            trace_store, feedback_store, start=baseline_start, end=baseline_end
        )

    metrics = [
        evaluate_metric(spec, recent[spec.name], baseline[spec.name]) for spec in METRIC_SPECS
    ]
    any_breach = any(m["breached"] for m in metrics)

    report = DriftReport(
        date=day.strftime("%Y%m%d"),
        recent_window_days=RECENT_WINDOW_DAYS,
        baseline_window_days=BASELINE_WINDOW_DAYS,
        metrics=metrics,
        any_breach=any_breach,
        updated_at=naive_utcnow(),
    )
    async with get_drift_report_store() as store:
        await store.upsert(report)

    if any_breach:
        breached = [m for m in metrics if m["breached"]]
        send_alert(
            "drift_detected",
            {"date": report.date, "breached": breached},
        )
    return report
