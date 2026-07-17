---
name: trace
description: Look up an OTel trace by session id, span id, or eval run id directly in Postgres — session summary, full span waterfall, and scores. Use when debugging a request/thread from its trace/session id, tracing a failed eval case from its run id, or investigating a `router_degraded`/`tool_compliance` score, cost spike, or error span.
---

# Trace lookup

A "trace" here is a `trace_sessions` row (ADR 0008) — one per graph invocation (chat turn / eval case). Its id is what `/admin`'s Sessions/Tracing tabs call the session id, and what `observability.otel.open_session` returns. Everything hangs off it: `trace_spans` (the waterfall — `GATEWAY_CALL`/`MODEL_ATTEMPT`/`FLOW_METHOD`/`TOOL`/`RETRIEVAL`/`INGESTION`/`KV_CACHE_HIT`/`SEMANTIC_CACHE_HIT`) and `trace_scores` (`cost_usd`, `tool_compliance`, `router_degraded`, eval criteria). Schema: `src/storages/postgres/models.py` (`TraceSession`/`TraceSpan`/`TraceScore`); read contract: `src/storages/interface.py`'s `SessionStore`/`TraceStore`.

## Prerequisites

Postgres running with the schema migrated: `just up && just db-migrate`. Connection string defaults to `postgresql://rag:rag@localhost:5433/rag` (`DATABASE_URL` in `.env` overrides — strip the `+asyncpg` driver suffix for `psql`).

## Look up by session id (trace id)

```bash
DB="${DATABASE_URL:-postgresql://rag:rag@localhost:5433/rag}"
DSN="postgres://${DB#*://}"
DSN="${DSN/+asyncpg/}"
SESSION_ID="<paste id>"

# Session summary
psql "$DSN" -c "SELECT id, kind, user_id, thread_id, request_id, eval_run_id, total_cost_usd, total_tokens, span_count, started_at, ended_at FROM trace_sessions WHERE id = '$SESSION_ID';"

# Span waterfall, parent-first
psql "$DSN" -c "SELECT id, parent_id, name, kind, model_id, provider, outcome, input_tokens, output_tokens, cost_usd, duration_ms, error FROM trace_spans WHERE session_id = '$SESSION_ID' ORDER BY id;"

# Scores attached to the session (or a specific span within it)
psql "$DSN" -c "SELECT id, span_id, name, data_type, value_num, value_str, comment, created_at FROM trace_scores WHERE session_id = '$SESSION_ID' ORDER BY created_at;"
```

If the app is running (`just dev`) and you have an admin bearer token, the equivalent is `GET /admin/sessions/{session_id}` (returns session + spans + scores in one JSON body, same data `_with_aggregate` overlays with live-computed totals) — prefer psql for ad hoc debugging, the endpoint when scripting against a live server.

## Look up by span id

Spans use OTel's own span-id space (16 hex chars), not `uuid7()` — `parent_id` on a child row resolves directly against a parent row's `id` within the same session, no join key needed.

```bash
psql "$DSN" -c "SELECT * FROM trace_spans WHERE id = '<span_id>';"
```

Once you have that row's `session_id`, run the session-id lookup above to see it in context (siblings, parent chain, session-level scores).

## Look up by eval run id

An admin-triggered eval run (`POST /admin/evals/runs`, `EvalRun.id` — the `run_id` shown in `/admin`'s Evaluate tab and its per-case history drawer, `EvalCaseResult.run_id`) fans out into one `trace_sessions` row *per case* (`kind = 'EVAL'`, `user_id = NULL`), each stamped with `eval_run_id` back to the run (`evals.runner.run_golden_set` opens one `open_session(TraceSessionKind.EVAL, eval_run_id=...)` per case — see `_score_case`). List every case's session for a run, then drill into whichever one you care about with the session-id lookup above:

```bash
RUN_ID="<paste eval run id>"

# One row per case that ran under this EvalRun, with its session id
psql "$DSN" -c "SELECT id AS session_id, started_at, ended_at, total_cost_usd, total_tokens FROM trace_sessions WHERE eval_run_id = '$RUN_ID' ORDER BY started_at;"

# Same, joined to the pass/fail outcome and scores for each case
psql "$DSN" -c "
  SELECT r.case_id, r.passed, r.session_id, r.duration_ms, r.notes
  FROM eval_case_results r
  WHERE r.run_id = '$RUN_ID'
  ORDER BY r.case_id;
"
```

`eval_case_results.session_id` is the same id as `trace_sessions.id` above (set by `evals.runner.persist_run_results`) — either query gets you to the session id to feed into the session-id lookup section. A `NULL` `session_id` on a result means `OTEL_TRACING_ENABLED` was unset when that run executed, not a broken link.

If the app is running, the equivalent without psql is `GET /admin/evals/suites/{suite_id}/cases/{case_id}/history` (each entry carries `session_id`) — the same data the case history drawer's "Session"/"Trace" columns show.

## Reading the result

- `outcome` on a span is `success | failure | skipped_circuit_open` — `failure`/`skipped_circuit_open` plus a non-null `error` (already PII-redacted, never raw prompt/completion text) is where to start on a bug report.
- A `MODEL_ATTEMPT` span carries the `ai_gateway.tracing.CallEvent` fields directly (`model_id`, `provider`, tokens, `cost_usd`, `duration_ms`); `GATEWAY_CALL` is the enclosing orchestration span, `FLOW_METHOD` a `RagFlow` step, `TOOL` a bounded tool-loop execution, `RETRIEVAL` the `search_documents` tool's dense+sparse+RRF+rerank pipeline, `AI_TOOL_DOMAIN_EXEMPLARS`/`AI_TOOL_EXEMPLARS` the tool router's Layer 1a/Layer 2 embedding-ranked lookups, `KV_CACHE_HIT` a reply served from `AIGateway.chat`'s exact-match Redis cache without a model attempt, `INGESTION` one document's parse/chunk/enrich/embed pipeline.
- `trace_scores.name = 'embedding_failed'` (CATEGORICAL, `value_str` = the failing `"<provider>:<model>"`, `comment` = the redacted cause) means `ai_gateway.embeddings.embed_text` exhausted a model in the chain, emitted from its `EMBEDDING_FAILURE` span. Worth checking on any "retrieval found nothing" report: `embed_text` never raises, so a failed embed degrades to an *empty channel* that otherwise reads as "nothing matched" rather than a fault.
- `trace_scores.name = 'router_degraded'` (CATEGORICAL, `value_str` = the cause) means Layer 1/2 tool routing broke at the infrastructure level (embedding/DB error, or the router's model chain exhausted) — distinct from a correct "no domain fits" verdict, which emits nothing.
- `trace_scores.name = 'tool_compliance'` (BOOLEAN via `value_num` 1.0/0.0) is judge-free: 1.0 the model called a tool on a confident domain match, 0.0 it didn't (there is no forced fallback anymore — a query with no relevant match just gets an honest answer).
- No rows for a given id: either it hasn't flushed yet (spans are written by fire-and-forget background tasks, `PostgresSpanProcessor`) or `OTEL_TRACING_ENABLED` was unset when the request ran (everything no-ops keyless).
