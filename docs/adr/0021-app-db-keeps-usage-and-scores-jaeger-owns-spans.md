# 0021 — App DB keeps token/cost + scores only; Jaeger owns span waterfalls

Supersedes [ADR 0010](0010-trace-partitioning-and-archival.md). Refocuses the
storage half of [ADR 0008](0008-observability-in-app-otel-not-langfuse.md).

## Context

ADR 0008 put every finished OTel span into `trace_spans` via
`PostgresSpanProcessor` — one INSERT + commit **per span**, on the hot path
of every chat turn: every model attempt (including fallback retries), every
tool call, every `@observe`d flow method. ADR 0010 then built daily
partitioning + Parquet-to-RustFS archival + a DuckDB read-back path
(`observability/archive.py`, `archive_query.py`, `just archive-traces`)
*purely to contain the growth that per-span write caused*.

That's a lot of machinery, and an in-app span waterfall is a worse debugging
tool than a purpose-built one. Meanwhile ADR 0020 moved work onto Hatchet,
which ships an OpenTelemetry instrumentor and a dashboard — so a real trace
backend (Jaeger) is now the natural home for span trees, correlated by
Hatchet's `workflow_run_id`.

But not everything in those tables is a debugging nicety. Token/cost feed
billing, `/admin/stats`, and `daily_stats`; the quality scores
(`retrieval_confidence`, `tool_compliance`, `router_degraded`, thumbs
feedback, `cost_usd`) feed drift detection (ADR 0016, a 7-day-vs-21-day
comparison) and experiment/canary results (ADR 0014). Those have to be
**complete** — a 10% sample of spend is not a number anyone can act on.

## Decision

Split the two OTel sinks by what each needs to be:

- **This app's Postgres keeps only what must be complete.** A new
  `UsageSpanProcessor` distils each `MODEL_ATTEMPT` span into one `llm_usage`
  row (tokens/cost/latency/outcome) plus the derived `cost_usd` score, and
  each `EMBEDDING_FAILURE` span into an `embedding_failed` score. **Every
  other span kind is ignored** — killing the per-span INSERT.
  `score_current_trace` still writes the rest of the scores directly.
  `trace_scores` stays; `trace_spans` is **dropped**.
- **Jaeger (any OTLP collector) gets the full span waterfall**, sampled at
  `OTEL_SAMPLE_RATE` (default 10%). Sampling is applied by a filtering
  processor at the *export edge* (`_TraceSampledProcessor`), **not** the
  provider's sampler — the provider sampler decides whether a span is
  recorded at all, and a non-recording span never fires `on_end`, which would
  silently drop that fraction of `llm_usage`/`trace_scores` too. The filter
  keeps a whole trace or drops it, decided deterministically from `trace_id`
  (mirroring `TraceIdRatioBased`), so a Hatchet task and its subtree — sharing
  one `trace_id` — export coherently.
- **`llm_usage` is `MODEL_ATTEMPT`-only**, day-partitioned by `started_at`
  (same `pg_partman` shape `trace_spans` had), with `duration_ms`/`outcome`
  required because drift computes p95 latency and error rate from them.
- **Retention is `pg_partman`'s own partition drop again** (`retention =
  '30 days'`, `retention_keep_table = false`) on both `llm_usage` and
  `trace_scores`. This reverses `20260711190326`'s "creation only, no
  retention", which existed *only* because the archiver was then the sole
  thing allowed to drop partition data. The archiver is gone, so partman's
  drop is once again the one retention mechanism — and the only one needed,
  since there's no cold-storage export to gate it behind. 30 days clears
  drift's 7+21-day window with margin. **Deleted**: `observability/archive.py`,
  `archive_query.py`, `TraceStore.stamp_archived`, `just archive-traces`, and
  `TraceSession.archived_at`/`archive_key`.
- **Trace scaffolding is Hatchet's, not hand-rolled.** `HatchetInstrumentor`
  emits the task-lifecycle spans that become the trace root and stamps
  `hatchet.*` onto child spans, so `@observe` spans and `model_attempt` nest
  under the task automatically. `open_session` no longer hand-rolls a parent
  tree: it records the `TraceSession` row scores/usage hang off, adopting
  Hatchet's `workflow_run_id` as the session id when running inside a task
  (so one id resolves in Jaeger, the dashboard, *and* this DB) and falling
  back to a generated `uuid7()` for non-task entry points (`just eval`,
  `just ingest`). It **no longer samples** — sampling moved to the export
  edge, and a session's billing/quality rows must be complete.
- **The `/admin` span UI is deleted**: `GET /admin/sessions`,
  `/sessions/{id}`, `/spans`, and `/documents/{id}/ingestion-trace`, plus the
  matching web tabs/drawers. Their substitute is Jaeger (linked by
  `workflow_run_id`). `/admin/stats` and experiment results survive,
  repointed at `llm_usage`.

## Consequences

- The per-span write is gone from the request path, and with it the entire
  ADR 0010 apparatus (partitioning-for-archival, Parquet, DuckDB, the RustFS
  export, the two-phase archive-then-drop, `duckdb` as a dependency).
- **90% of sessions have no viewable trace** — only a sampled 10% reach
  Jaeger. Accepted: span trees are for characterising behaviour and chasing a
  live incident, not for auditing every request; billing and quality data,
  which *is* audited, stays at 100%. Raise `OTEL_SAMPLE_RATE` if a given
  investigation needs more.
- `ai_gateway.tracing`'s contract (`SPAN_KIND_ATTR`, `_COST_SCORE`,
  `_EMBEDDING_FAILED_SCORE`) is unchanged — `OtelTracer` already sets every
  attribute `llm_usage` needs, and remains the **only** source of that data
  (Hatchet's instrumentation sees task boundaries and knows nothing about a
  model call inside one).
- `IngestionJob.trace_session_id` is now vestigial (the ingestion-trace
  endpoint is gone). Column kept to avoid a migration for a dead field; it's
  simply not read.
- Losing the in-app waterfall means an operator debugging a specific request
  needs Jaeger up (`just up-obs`) *and* that request to have been sampled.
  The `workflow_run_id` correlation makes the Hatchet dashboard a second
  entry point for the run's lifecycle even when its spans weren't sampled.
- **Update:** the Hatchet dashboard is now a *first-class* waterfall, not just
  a lifecycle entry point. `HatchetInstrumentor` also ships the app's custom
  spans (`@observe` flow methods, `model_attempt`, tools, retrieval) to the
  Hatchet engine's own OTLP collector, on by default
  (`HatchetSettings.hatchet_otel_collector_enabled`, wired in
  `orchestrator.client.instrument_otel`). This is unsampled and additive to the
  sampled Jaeger export — a span can reach both collectors, each its own
  `BatchSpanProcessor` on the shared provider — so a chat turn's full tree is
  browsable in the Hatchet UI under its run without needing `just up-obs`.
  Turn it off to fall back to engine-generated task spans only.
