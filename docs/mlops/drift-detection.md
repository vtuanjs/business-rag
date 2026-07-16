# Drift detection

> Code: `src/observability/drift.py` · Rationale: [ADR 0016](../adr/0016-drift-detection.md)

## The idea

A RAG system degrades *silently*. No exception fires when the corpus goes stale relative to new
questions, a provider quietly changes a model behind an alias, retrieval confidence sags, cost
creeps, or users start thumbs-downing more. These show up only as a slow drift in aggregate metrics
that nobody is watching. Drift detection is the job that watches — comparing a recent window to a
baseline and paging when something moves.

## How it's wired here

`observability.drift.compute_drift(day)` compares a **recent window** (7 days ending `day`) against a
**baseline window** (the preceding 21 days). It's self-scheduled with the same two-phase-claim
shape as the daily-stats rollup ([ADR 0010](../adr/0010-trace-partitioning-and-archival.md)) — Beat
daily, plus a startup catch-up — and self-heals a missed day.

Crucially, it needs **no new instrumentation**: every metric is a second read of telemetry the
system already records.

| Metric | Source | Direction | Threshold kind |
|---|---|---|---|
| `retrieval_confidence` mean | `trace_scores` | lower is worse | relative (15%) |
| `tool_compliance` mean | `trace_scores` | lower is worse | relative (15%) |
| `error_rate` | `MODEL_ATTEMPT` spans (`outcome`) | higher is worse | absolute (0.05) |
| `p95_latency_ms` | `MODEL_ATTEMPT` spans (`duration_ms`) | higher is worse | relative (50%) |
| `cost_per_attempt_usd` | spans (`cost_usd`) | higher is worse | relative (30%) |
| `feedback_down_rate` | `chat_message_feedback` | higher is worse | absolute (0.10) |

Each metric has a `MetricSpec` (`METRIC_SPECS`) declaring its direction and threshold. Relative
thresholds suit open-ended metrics (latency, cost); absolute thresholds suit rates already in
[0, 1] (error rate, down rate). A window with no data reports null and **never counts as a breach**
— you can't detect drift against nothing (this also means a brand-new deployment won't false-alarm).

The job writes one `DriftReport` per UTC day (per-metric detail + a top-line `any_breach`) and, on
any breach, pages via `send_alert("drift_detected", ...)`. Browse at `/admin/drift`.

It lives in `observability` (standalone, no business-domain import) because it's pure monitoring
over persisted telemetry.

## Operating it

```bash
just drift                                   # compute yesterday's report (Beat runs it daily)
curl /admin/drift -H "Authorization: Bearer $ADMIN"          # recent reports (any_breach flags)
curl /admin/drift/20260715 -H "Authorization: Bearer $ADMIN" # one day's full per-metric detail
```

A breach also fires an alert if `ALERT_WEBHOOK_URL` is set (same keyless-is-free pattern as
tracing) — wire it to Slack/PagerDuty in production.

## Simulated vs. real

- **Real:** the windowing, the metric math, the threshold logic, the report, the alert.
- **Needs traffic:** with no sessions in either window, every metric is null and `any_breach` is
  false — correct behaviour, but you won't see drift until real traffic (or eval runs) populate
  both windows. See `tests/test_drift.py` for a seeded end-to-end example.

## Taking it to production

- **Add input/embedding drift.** The current metrics are all *outcome* drift (quality, cost,
  latency, satisfaction). The most predictive RAG drift signal is *input* drift — the distribution
  of query embeddings (or retrieved-chunk topics) shifting. It's not built here because the system
  doesn't retain query embeddings over time; once it does, add a metric like PSI over a query-
  embedding centroid, or a KS test on a projected dimension. This is the single highest-value
  extension.
- **Normalize for seasonality.** A Monday-vs-weekend or launch-spike comparison can false-positive.
  Compare like-to-like periods, or fit and subtract a weekly baseline.
- **Tune thresholds to your variance.** The defaults are deliberately generous (catch regressions,
  not noise). Measure a stable deployment's week-to-week variance and set thresholds a few sigma out.
- **Route breaches somewhere actionable.** Today a breach is a report + a page. Next step: connect
  specific breaches to a runbook entry (see the [incident-response playbook](incident-response-playbook.md))
  or to an automated response (e.g. a cost breach pausing an expensive experiment).
