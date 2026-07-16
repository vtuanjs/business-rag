# 0014 — Online experiments: A/B tests and canary rollouts

## Context

Changing what the chat agent does in production — a new model chain, a reworded system prompt, a
different temperature — is a bet. Shipping it to 100% of traffic and watching aggregate dashboards
is a slow, low-signal way to learn whether the bet paid off, and a risky way to roll a change out
(a regression hits everyone before anyone notices). Two standard practices address this: **A/B
testing** (split traffic across variants and *measure* which is better) and **canary releases**
(send a new variant to a small slice and *auto-roll-back* if it misbehaves). Both were deferred as
"needs real production traffic"; this ADR builds the machinery so it's ready when that traffic
exists.

## Decision

One `experiments` package, one `Experiment` table, two `ExperimentKind`s (`AB_TEST`, `CANARY`) —
same variant/assignment machinery, different decision procedure.

- A variant is a weighted override block on the per-turn `RagContext` (`chat_model_chain`,
  `chat_system_prompt`, `chat_temperature`) — exactly the fields that are already runtime-injectable
  config. Concrete `"provider:model"` ids inside a chain override come from the admin at creation
  time (picked from `GET /admin/evals/models`, i.e. the gateway's own `known_model_ids`), so no
  business-domain code names a model — the model-routing-is-config rule (ADR 0004 / rules) still
  holds even for an A/B arm that swaps the model.
- Assignment is a **pure deterministic hash** of `(experiment_id, unit_id)` → variant, salted by the
  experiment id (`experiments.assignment`). It's sticky (a unit always lands in the same arm) and
  needs no DB read to *decide*; the persisted `ExperimentAssignment` row exists for exposure counts
  and audit. Unit scope is per-user (default) or per-thread.
- The engine plugs in at exactly **one seam**: `api.service.build_chat_state_and_context` calls
  `assign_running_experiments` + `apply_overrides`. No flow, node, module, or tool is aware
  experiments exist.
- Each chat turn **tags its trace session** with a CATEGORICAL `experiment` score
  (`"<experiment_id>:<variant_key>"`). That tag is the join key for results — per-variant quality /
  cost / latency are computed *live* from `trace_spans`/`trace_scores`
  (`experiments.service.experiment_results`), reusing the observability data already being recorded
  (ADR 0008) instead of standing up a separate metrics pipeline.
- A canary adds an automated decision procedure (`experiments.canary`, scheduled every 15 min by
  Celery Beat): once the candidate variant has accrued `min_samples` sessions, it's evaluated
  against a `CanaryGuard` (max error rate / p95 latency / cost-per-session, min retrieval
  confidence). A breach → `ROLLED_BACK`; a clean check → `PROMOTED`; either way the experiment
  leaves `RUNNING` and `observability.alerts.send_alert` pages. The verdict is edge-triggered on the
  status change, so redundant scheduler ticks / replicas can't double-decide or double-alert.

## Consequences

- Experiments are config, not code: an admin creates/starts/stops one over `/admin/experiments`
  with no deploy. A promoted canary is *marked* promoted — actually making the candidate config the
  new default is still a deliberate config/deploy step, not something a background job does to
  `Settings` behind an operator's back.
- Results are only as rich as the trace scores being emitted. Today that's `retrieval_confidence`,
  `tool_compliance`, cost, and latency; any new `score_current_trace` metric automatically becomes
  sliceable per variant with no results-code change.
- Assignment stickiness is deterministic, so backfilling or recomputing an assignment can never
  move a unit between arms — the hash is the source of truth, the row is a cache/audit.
- Deliberately **not** built (left for when real traffic exists): statistical-significance testing
  (the results view reports means/counts, not p-values or confidence intervals — a human or an
  external stats step decides "is this difference real"), multi-armed-bandit auto-allocation, and
  mutually-exclusive experiment groups (overlapping experiments layer their overrides in order,
  last-writer-wins per field). These are analysis/allocation policy on top of the same data, not
  new plumbing.

See `docs/mlops/ab-testing-and-canary.md` for the operator's walkthrough.
