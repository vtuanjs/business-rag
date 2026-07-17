# 0008 — In-app observability on OpenTelemetry, not Langfuse

> **Partly refocused by [ADR 0021](0021-app-db-keeps-usage-and-scores-jaeger-owns-spans.md).**
> The decision to run observability on in-app OTel (rather than Langfuse) still
> holds. What changed is the *storage* half: the app DB no longer stores span
> waterfalls (`trace_spans` is gone; full spans go to Jaeger, sampled). It keeps
> only `llm_usage` (token/cost) + `trace_scores` (quality), which must be
> complete. Trace correlation is now Hatchet's `workflow_run_id`, not a
> hand-rolled contextvar parent tree — which also resolves this ADR's note that
> a per-span `Sampler` could leave a session with gaps (sampling now happens at
> the export edge, per whole trace).

## Context

The gateway emits rich per-call telemetry (`ai_gateway.tracing.CallEvent`:
latency, tokens, cost, cache hits, fallback/circuit outcomes), and flows emit
deterministic scores (`tool_compliance`, `router_degraded`, `cost_usd`) plus
eval results (`evals`). All of it was exported to **Langfuse**: a
`LangfuseCostTracer` (`GatewayTracer`), a thin `langfuse_utils` seam
(`langfuse_callbacks` / `score_current_trace` / `update_current_*`), and a
monitoring-as-code CLI (`observability/langfuse_monitoring.py`,
`just langfuse-bootstrap`) that pushed score configs + dashboard widgets into
the Langfuse server from versioned specs.

The design was already built around **stable seams** — a tracer Protocol and a
one-file utils module — precisely so the backend could change.

## Problem

Langfuse is external, and the integration we actually want is *inward*:

- **Evals can't become an admin action.** An eval authored in source
  (`GOLDEN_SET`) has no path to "an admin opens the dashboard, sees the suite,
  picks a model to test it against, clicks Run, reads results." The loop is
  edit-Python → `just eval` on CI → scores on anonymous Langfuse traces.
  Langfuse ingests traces/scores; it doesn't run *our* flows on demand.
- **Dashboards live in a UI we don't own.** `langfuse_monitoring.py` exists only
  to force clicked-in-a-UI state into versioned specs — and two steps (pin a
  widget, wire an alert) still can't be automated. We're fighting the tool.
- **Trace/eval data can't join anything.** Every other operational record
  (escalations, accounts, chat history) is in our Postgres and queryable from
  `/admin`. Traces and eval results are the one class that isn't, so they can't
  sit next to the escalation backlog an admin already reviews.

## Decision

Move observability **in-app**: instrument with **OpenTelemetry** (vendor-neutral
API), export spans/scores into **our own Postgres** via `storages` Protocols, and
build **sessions / tracing / evaluate** into `/admin`.

- Replace `LangfuseCostTracer` with an `OtelTracer` (same `GatewayTracer`
  Protocol) in `ai_gateway/tracing.py`. It imports only the OTel API — allowed,
  because OTel (like `langfuse` before it) is a *base* dependency, not
  tutor-specific, so `ai_gateway`'s no-tutor-domain-imports rule
  ([ADR 0004](0004-standalone-packages-import-direction.md)) still holds.
- Replace `langfuse_utils` with an OTel-backed module of the **same function
  shapes**, so call sites in `tutor_flow` / `router` / `service` /
  `evals/runner` change only their import line.
- New Postgres tables (`trace_sessions`, `trace_spans`, `trace_scores`,
  `eval_suites`/`eval_cases`, `eval_runs`/`eval_case_results`) behind new
  `storages` Protocols (`SessionStore`, `TraceStore`, `EvalCatalogStore`,
  `EvalRunStore`), wired in `providers.py` — the one DI seam.
- Evals sync from source to a DB catalog (`just sync-evals`, same
  hash-and-upsert shape as `sync-tools`/`sync-examples`), and an admin runs a
  suite from the dashboard **against a model they select**
  (`POST /admin/evals/runs`), reusing the runner's existing
  `_single_model_context(model_id)` single-model-pin path.
- Delete `observability/langfuse_monitoring.py` + `just langfuse-bootstrap`;
  dashboards are now our own admin UI.

Full design, data model, and phased migration:
[`docs/tracing-in-admin.md`](../tracing-in-admin.md).

## Why OpenTelemetry rather than writing rows directly

We already have `CallEvent` and could write trace rows ourselves. OTel earns its
dependency on three counts: (1) **context propagation** across async boundaries —
the session/parent-span plumbing is the hard part, and OTel solves it; (2) an
**escape hatch** — if the in-app dashboard ever isn't enough, a config flip also
exports OTLP to Jaeger/Tempo/a collector without touching instrumentation, so we
don't recreate the lock-in we're leaving; (3) optional ecosystem instrumentation
(FastAPI/httpx) later. The only bespoke piece is the custom span processor that
writes to Postgres via a `storages` Protocol.

## Consequences

- **We operate observability infra now.** Retention, sampling, and dashboards
  were free with Langfuse; we own them. Mitigated by small tables (no raw
  prompt/completion text; errors PII-redacted, same stance as `LoggingTracer`)
  and deferred head/tail sampling as a span-processor config.
- **Keyless/offline contract preserved.** Every Langfuse hook was gated on
  `LANGFUSE_PUBLIC_KEY` and no-op'd otherwise; the OTel exporter keeps the same
  best-effort, off-unless-configured contract, so the suite still runs with no
  keys and no network (`tests/conftest.py`'s SQLite engine — all new tables use
  string enums + plain `JSON`, no pgvector/array quirks).
- **`just eval` and CI are unchanged** — same runner, a DB sink instead of the
  Langfuse-score sink; the CLI path stays.
- **Import direction holds.** The selectable model list for the eval dropdown
  originates in `ai_gateway` (via `GET /admin/evals/models`); `evals` passes
  the chosen `"provider:model"` string through to `_single_model_context`
  exactly as it already passes `EVAL_MODEL` — never a hardcoded `Model` name in
  a tutor-domain package ([architecture rules](../../.claude/rules/architecture.md)).
- **Not rebuilding Langfuse.** No annotation queues, prompt management, or
  arbitrary metric explorer at launch — only sessions, tracing, and the eval
  loop the product needs.

## Related

- [ADR 0004](0004-standalone-packages-import-direction.md) — why `ai_gateway`
  can depend on OTel/`langfuse` (base deps) but never on a tutor-domain
  package, and why the tracer/score seams are duplicated rather than imported
  across the boundary.
- [ADR 0003](0003-escalation-audit-vs-cache-split.md) — the `/admin` review
  surface + `EscalationStore` DI shape this reuses for the new stores/routes.
