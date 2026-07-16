# 0016 — Drift detection

## Context

A RAG system's quality erodes silently: the document corpus grows stale relative to the questions
being asked, a provider quietly changes a model behind an alias, retrieval confidence sags, costs
creep, users start thumbs-downing more. None of these throw an error — they show up only as a slow
drift in aggregate metrics that nobody is watching on a Tuesday. "Drift detection" was deferred as
needing real production traffic; this ADR builds the monitor so a regression pages instead of
accumulating unnoticed.

## Decision

`observability.drift` is a scheduled, self-healing job (same two-phase-claim shape as the
`daily_stats` rollup, ADR 0010) that compares a **recent window** (7 days) against a **baseline
window** (the preceding 21 days) across metrics already flowing into the trace store — so it needs
no new instrumentation, only a second read:

- `retrieval_confidence` mean, `tool_compliance` mean (from `trace_scores`)
- error rate, p95 latency (from `MODEL_ATTEMPT` `trace_spans`)
- cost per model attempt (spans)
- thumbs-down rate (from `chat_message_feedback`)

Each metric has a `MetricSpec` declaring which direction is *worse* and a threshold — relative
(proportional change, for open-ended metrics like latency/cost) or absolute (for rates already in
[0, 1] like error rate). A window with no data reports its value as null and never counts as a
breach — you can't detect drift against nothing. The job writes one `DriftReport` per UTC day
(`metrics` + a top-line `any_breach`), and on any breach calls `observability.alerts.send_alert`
(`drift_detected`). It's browsable at `/admin/drift`.

Placement: `observability` (standalone, no business-domain import) because drift detection is pure
monitoring over persisted telemetry — it reads the same stores the rest of the package does and has
no opinion on chat/RAG semantics.

## Consequences

- Drift detection is a **monitor, not a gate**: it never changes routing, blocks traffic, or
  rewrites config. It raises a flag; a human (or, later, a canary/rollback policy) decides what to
  do. Keeping it side-effect-free is what makes it safe to run unattended.
- It's cheap and reuses existing data — no shadow metric store, no separate collection path. The
  cost is two windowed aggregate queries per day.
- Thresholds are deliberately generous defaults (a real regression, not routine noise) and live in
  code (`METRIC_SPECS`) rather than per-deployment config — tuning them to a specific deployment's
  baseline variance is a natural follow-up.
- Deliberately not built: **input/embedding drift** (comparing the distribution of query
  embeddings, or retrieved-chunk topics, recent-vs-baseline) — the single most predictive RAG drift
  signal, but it needs query embeddings retained over time, which this system doesn't store today.
  The current metrics are all *outcome* drift (quality/cost/latency/satisfaction). Adding an
  embedding-distribution metric (e.g. PSI over a centroid, or a KS test) is the highest-value
  extension once query embeddings are persisted. Also not built: seasonality/day-of-week
  normalization (a Monday-vs-weekend comparison can false-positive), left for when real traffic
  reveals the seasonal shape.

See `docs/mlops/drift-detection.md` for the operator's walkthrough.
