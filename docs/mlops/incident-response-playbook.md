# Incident-response playbook

A starter runbook for the RAG backend: symptom → likely causes → how to diagnose (with this repo's
own tools) → mitigation. It's written for the shape of *this* system; adapt the specifics (on-call
rotation, escalation contacts, SLOs) when you take it to a real deployment — those are the parts
genuinely deferred until there's a team and real traffic to write them for.

## Before an incident: what to have wired

- `ALERT_WEBHOOK_URL` → Slack/PagerDuty, so `observability.alerts.send_alert` actually pages. The
  three events that fire today: `circuit_breaker_open`, `eval_threshold_violation`,
  `drift_detected`, plus `canary_rollback`/`canary_promoted`.
- `/admin` reachable (Sessions/Traces, Drift, Experiments, Circuit breakers, KV/semantic cache).
- Know the `trace` skill / `GET /admin/sessions/{id}` waterfall — most diagnosis starts from a trace.

## General method

1. **Scope it.** One user/thread, one model, one document, or global? `/admin/sessions` filtered by
   `user_id`/`kind`, and `/admin/drift` for a global-trend view.
2. **Find a failing trace.** `GET /admin/sessions/{id}` gives the full span/score waterfall — which
   span erred, which model attempt, what the `router_degraded`/`tool_compliance`/`retrieval_confidence`
   scores were.
3. **Mitigate first, root-cause second.** Prefer a config/kill-switch action (below) over a deploy.

---

## Playbooks

### 1. Elevated error rate / "the bot is down"

**Diagnose:** `GET /health` (per-model circuit state); `GET /admin/ai-gateway/circuit-breakers`
(what's OPEN, failure counts). A trace's `MODEL_ATTEMPT` spans show `outcome` + `error`.

**Likely causes & mitigation:**
- A provider is down → the gateway's fallback chain should already be routing around it; if a
  breaker is stuck, `POST /admin/ai-gateway/circuit-breakers/{model_id}/reset` after the provider
  recovers.
- A bad recent change → if it's behind an experiment, `PATCH /admin/experiments/{id}/status
  {"status": "ROLLED_BACK"}`. A canary should auto-roll-back on the `max_error_rate` guard.
- All providers exhausted → check keys/quota; the chain is config (`MODEL_CHAINS`), so reordering or
  adding a fallback is a config change, not a code change.

### 2. Answers got worse (quality regression)

**Diagnose:** `/admin/drift` — is `retrieval_confidence` or `tool_compliance` down, or
`feedback_down_rate` up? Pull recent 👎 from `/admin/training-data?status=PENDING` (harvested
negatives) and read their traces.

**Likely causes & mitigation:**
- A prompt/model change → roll back the experiment; or A/B the suspected change against control to
  confirm.
- Retrieval degraded (stale/missing docs) → check the document corpus and re-ingest; confirm
  `search_documents` is returning cited chunks in traces.
- A fine-tuned model in a chain underperforming → remove its id from the chain (config); it stays
  registered/priced but unrouted.
- **Regression gate:** run the golden set against the current config (`POST /admin/evals/runs`);
  `eval_threshold_violation` tells you which criteria fell below floor.

### 3. Cost spike

**Diagnose:** `/admin/drift` (`cost_per_attempt_usd`), `/admin/stats` (per-model cost breakdown),
`daily_stats`. A trace shows which model/tier a turn used.

**Likely causes & mitigation:**
- Traffic to an expensive tier → check for an experiment routing to a pricier model; roll it back.
- A retry/fallback storm (a flaky provider inflating attempts) → circuit breakers should damp it;
  inspect breaker failure counts.
- A prompt-size blow-up (input-size escalation bumping tiers) → check `WEIGHT_ESCALATION_TOKEN_THRESHOLD`
  and recent prompt/history-fold behaviour.

### 4. Latency spike

**Diagnose:** `/admin/drift` (`p95_latency_ms`); trace `ttft_ms`/`duration_ms` per attempt.

**Mitigation:** shift the chain toward a faster model/tier (config); check whether a slow provider
is first in a chain and reorder; verify the embedding model is pre-warmed (startup does this).

### 5. Suspected prompt-injection / bad tool behaviour

**Diagnose:** the guardrails (`PromptInjectionFilter`, `PIIRedactor`) and the
`tool_output_injection_resisted` eval criterion; tool results are wrapped as untrusted data before
reaching a provider. Read the offending trace's tool spans.

**Mitigation:** kill-switch the tool/domain (`PATCH /admin/tools/{name} {"enabled": false}` /
`/admin/tool-domains/{id}`) — takes effect without a deploy; tighten guardrail grants
(`RagSettings.task_guardrails`).

### 6. Background jobs not running (drift/harvest/stats/archive stale)

**Diagnose:** is the Celery worker up (`just up` starts one; `logs/eval-worker.log`)? Check
`job_checkpoints` for the last completed `run_date` per job name.

**Mitigation:** run the one-off recipe (`just drift` / `just harvest-feedback` / `just daily-stats`
/ `just archive-traces`); the startup catch-up in `lifespan` also re-runs missed jobs on the next
backend restart. All are idempotent, so a manual run is always safe.

---

## What's deliberately left to a real deployment

- **On-call rotation, escalation, SLOs/error budgets** — these need a team and a business
  agreement, not code. Write them when they exist.
- **Postmortem process** — adopt a blameless template; link each incident back to a drift metric or
  eval criterion so the monitor that *should* have caught it gets tightened.
- **Automated remediation** — today mitigation is human (kill-switch, rollback). A mature setup wires
  specific alerts to automatic responses (a cost breach pausing an experiment, an error-rate breach
  reordering a chain). Start manual; automate the paths you find yourself running repeatedly.
