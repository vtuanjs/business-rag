---
name: trace
description: Look up an OTel trace by session id, span id, or eval run id. Postgres holds session summary, llm_usage (per-model-call rows), and trace_scores; the full span waterfall lives in Hatchet's dashboard / Jaeger, not Postgres (ADR 0021). Use when debugging a request/thread from its trace/session id, tracing a failed eval case from its run id, or investigating a `router_degraded`/`tool_compliance` score, cost spike, or error.
---

# Trace lookup

A "trace" here is a `trace_sessions` row (ADR 0008) — one per graph invocation (chat turn / eval case). Its id is what `/admin`'s Sessions/Tracing tabs call the session id, and what `observability.otel.open_session` returns.

**Since ADR 0021, Postgres does NOT store a span waterfall.** There is no `trace_spans` table. Only two things land in Postgres per session:
- `llm_usage` — one row per `MODEL_ATTEMPT` (model_id, provider, outcome, tokens, cost_usd, ttft_ms, duration_ms, started_at), FK'd to `trace_sessions.id`.
- `trace_scores` — every other score (`cost_usd`, `tool_compliance`, `router_degraded`, `retrieval_confidence`, `prompt_version`, eval criteria, ...), each row carrying the OTel `span_id` it was attached to (not joinable to a span row — there isn't one — just a label).

Every other span kind (`GATEWAY_CALL`, `FLOW_METHOD`, `TOOL`, `RETRIEVAL`, `INGESTION`, `KV_CACHE_HIT`, ...) is sampled (`OTEL_SAMPLE_RATE`, default 0.1) and exported only to **Jaeger** (or whatever OTLP collector `just up-obs` runs) — full step-by-step timing/errors live there, not in this DB. **Trace correlation is Hatchet's**: chat turns and background jobs run as Hatchet tasks, so `trace_sessions.id` *is* the Hatchet `workflow_run_id` — the same id resolves in the Hatchet dashboard, in Jaeger, and in this DB. Schema: `src/storages/postgres/models.py` (`TraceSession`, `LlmUsage`, `TraceScore`); read contract: `src/storages/interface.py`'s `SessionStore`/`TraceStore`.

## Prerequisites

Postgres running with the schema migrated: `just up && just db-migrate`. Connection string defaults to `postgresql://rag:rag@localhost:5433/rag` (`DATABASE_URL` in `.env` overrides — strip the `+asyncpg` driver suffix for `psql`).

For the actual span waterfall (timings/errors of individual steps), you need `just up-obs` running with `OTEL_TRACING_ENABLED=1` + `OTEL_EXPORTER_OTLP_ENDPOINT` set at the time the request ran (`.env.example`) — then open Jaeger and search by the session id (= Hatchet `workflow_run_id`), or open that workflow run directly in the Hatchet dashboard. If tracing wasn't on, or the trace wasn't sampled, there's no waterfall to recover — only the `llm_usage`/`trace_scores` rows below survive regardless of sampling (`UsageSpanProcessor`/`score_current_trace` write unconditionally once tracing is enabled at all).

## Look up by session id (trace id)

```bash
DB="${DATABASE_URL:-postgresql://rag:rag@localhost:5433/rag}"
DSN="postgres://${DB#*://}"
DSN="${DSN/+asyncpg/}"
SESSION_ID="<paste id>"

# Session summary
psql "$DSN" -c "SELECT id, kind, user_id, thread_id, request_id, eval_run_id, total_cost_usd, total_tokens, span_count, started_at, ended_at FROM trace_sessions WHERE id = '$SESSION_ID';"

# Per-model-call usage rows (the closest thing to a "waterfall" this DB has)
psql "$DSN" -c "SELECT id, model_id, provider, outcome, input_tokens, output_tokens, cost_usd, ttft_ms, duration_ms, started_at FROM llm_usage WHERE session_id = '$SESSION_ID' ORDER BY started_at;"

# Scores attached to the session (or a specific span within it, by span_id label only)
psql "$DSN" -c "SELECT id, span_id, name, data_type, value_num, value_str, comment, created_at FROM trace_scores WHERE session_id = '$SESSION_ID' ORDER BY created_at;"
```

A thread can hold several sessions (one per chat turn) — if searching by a **thread id** rather than a session id, list them first:

```bash
psql "$DSN" -c "SELECT id, kind, started_at, ended_at, total_cost_usd, total_tokens FROM trace_sessions WHERE thread_id = '<thread_id>' ORDER BY started_at;"
```

For the full span waterfall of one session: open Jaeger (`just up-obs`, Jaeger UI) or the Hatchet dashboard and search/open by this same id (`workflow_run_id`).

If the app is running (`just dev`) and you have an admin bearer token, `GET /admin/sessions/{session_id}` returns the session + `llm_usage` rows + scores in one JSON body — prefer psql for ad hoc debugging, the endpoint when scripting against a live server.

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

- `llm_usage.outcome` is `success | failure | skipped_circuit_open` — a non-`success` row is where to start on a bug report; check `trace_scores` for a `cost_usd` row with a matching `comment` (`"<provider>:<model>"`) to cross-reference which attempt it was.
- `trace_scores.name = 'embedding_failed'` (CATEGORICAL, `value_str` = the failing `"<provider>:<model>"`, `comment` = the redacted cause) means `ai_gateway.embeddings.embed_text` exhausted a model in the chain. Worth checking on any "retrieval found nothing" report: `embed_text` never raises, so a failed embed degrades to an *empty channel* that otherwise reads as "nothing matched" rather than a fault.
- `trace_scores.name = 'router_degraded'` (CATEGORICAL, `value_str` = the cause) means Layer 1/2 tool routing broke at the infrastructure level (embedding/DB error, or the router's model chain exhausted) — distinct from a correct "no domain fits" verdict, which emits nothing.
- `trace_scores.name = 'tool_compliance'` (BOOLEAN via `value_num` 1.0/0.0) is judge-free: 1.0 the model called a tool on a confident domain match, 0.0 it didn't (there is no forced fallback anymore — a query with no relevant match just gets an honest answer).
- `trace_scores.name = 'retrieval_confidence'` (NUMERIC, the top reranked result's RRF score) is emitted only on a real reranked pass — its absence on a turn that clearly called `search_documents` is itself a signal (degraded to unreranked order, or the tool wasn't actually invoked). A value near 0 on a turn that should have matched existing content usually means the query text handed to the tool wasn't self-contained (e.g. a bare follow-up reply with no resolved context) rather than a missing document.
- No rows for a given id: either `llm_usage`/`trace_scores` haven't flushed yet (written by fire-and-forget background tasks, `PostgresSpanProcessor`/`UsageSpanProcessor`) or `OTEL_TRACING_ENABLED` was unset when the request ran (everything no-ops keyless). For the waterfall specifically, also check `OTEL_SAMPLE_RATE` didn't drop this trace at export time.
