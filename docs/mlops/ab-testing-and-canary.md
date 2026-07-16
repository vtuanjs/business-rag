# A/B testing and canary rollouts

> Code: `src/experiments/` · Rationale: [ADR 0014](../adr/0014-online-experiments-ab-and-canary.md)

## The idea

You have a change to the chat agent — a different model, a reworded system prompt, a lower
temperature — and one of two questions:

- **"Which is better?"** → an **A/B test**: split traffic across variants and compare outcomes.
- **"Is this new thing safe to roll out?"** → a **canary**: send it to a small slice, watch its
  health, and auto-roll-back if it misbehaves.

Both are the same underlying machinery (weighted variants + sticky assignment + trace tagging);
they differ only in the *decision procedure* on top.

## How it's wired here

### A variant is a `RagContext` override

The per-turn `RagContext` already holds the knobs a change would touch (`chat_model_chain`,
`chat_system_prompt`, `chat_temperature`). A `Variant` is just a weighted partial override of those:

```python
Variant(key="terse", weight=1.0,
        overrides=VariantOverrides(chat_temperature=0.1, chat_system_prompt="Answer in one sentence."))
```

Model ids inside a `chat_model_chain` override are supplied by the admin at creation time (from
`GET /admin/evals/models`). Business-domain code never names a model — the routing-is-config rule
holds.

### Assignment is a pure hash

`experiments.assignment.assign(experiment_id, unit_id, variants)` hashes `(experiment_id, unit_id)`
to a fraction in [0, 1) and picks a variant by cumulative weight. Properties that matter:

- **Deterministic + sticky** — a unit always lands in the same arm, no DB read needed to decide.
- **Salted by experiment** — the same user is bucketed independently across experiments, so arms
  don't correlate.

The `ExperimentAssignment` row that gets written is for *exposure counting and audit*, not for
deciding the arm.

### One integration seam

`api.service.build_chat_state_and_context` calls `assign_running_experiments` then
`apply_overrides`. That's the only place experiments touch the chat path. Each turn then tags its
trace session:

```
score_current_trace(name="experiment", value="<experiment_id>:<variant_key>", data_type="CATEGORICAL")
```

### Results are a query, not a pipeline

`experiments.service.experiment_results` finds each variant's sessions by that tag
(`TraceStore.session_ids_for_score`) and aggregates their existing scores (`retrieval_confidence`,
`tool_compliance`) and cost. Add any new `score_current_trace` metric anywhere and it becomes
sliceable per variant for free.

### A canary adds an auto-decision

`experiments.canary.evaluate_canaries` (Celery Beat, every 15 min) evaluates each RUNNING canary's
candidate variant against its `CanaryGuard` once `min_samples` sessions have accrued:

- breach (error rate / p95 latency / cost too high, or retrieval confidence too low) → `ROLLED_BACK`
- clean → `PROMOTED`

Either verdict moves the experiment out of `RUNNING` and pages via `send_alert`. Because it's
edge-triggered on that status change, redundant ticks/replicas can't double-decide.

## Operating it

Create an A/B test (admin):

```bash
curl -X POST /admin/experiments -H "Authorization: Bearer $ADMIN" -d '{
  "name": "terse-prompt-test",
  "kind": "AB_TEST",
  "unit_scope": "user",
  "variants": [
    {"key": "control", "weight": 1.0, "overrides": {}},
    {"key": "terse",   "weight": 1.0, "overrides": {"chat_temperature": 0.1}}
  ]
}'
# then start it:
curl -X PATCH /admin/experiments/$ID/status -d '{"status": "RUNNING"}'
```

A canary — smallest-weight arm is the candidate by convention (or name a `baseline_variant_key`):

```json
{
  "name": "new-model-canary",
  "kind": "CANARY",
  "variants": [
    {"key": "stable", "weight": 9.0, "overrides": {}},
    {"key": "candidate", "weight": 1.0, "overrides": {"chat_model_chain": ["anthropic:claude-haiku-4-5"]}}
  ],
  "guardrails": {"max_error_rate": 0.05, "max_p95_latency_ms": 4000, "min_samples": 50}
}
```

- Read results: `GET /admin/experiments/{id}/results`
- Force a canary check now: `just canary-check`
- Stop / decide manually: `PATCH /admin/experiments/{id}/status` with `COMPLETED` / `PROMOTED` /
  `ROLLED_BACK`.

## Simulated vs. real

- **Real:** everything — assignment, override application, trace tagging, results, the canary
  decision + alert.
- **Needs traffic:** there's nothing to compare until real chat turns flow through running
  experiments. Drive some traffic (or the eval runner) and results populate.

## Taking it to production

- **Add statistical significance.** The results view reports means and counts, not p-values. Before
  acting on an A/B result, run a proper test (two-proportion z-test for pass rates, Mann–Whitney for
  score distributions) — either in the results computation or an external notebook. Don't ship on a
  10-session "win".
- **Guard against peeking.** Decide sample size up front; don't stop the moment it looks good.
- **Promotion is still a deploy.** A `PROMOTED` canary is a *recommendation*. Wire promotion to your
  config/deploy pipeline deliberately — this repo does not rewrite `Settings` from a background job
  on purpose.
- **Seasonality.** A canary that only sees a few hours can be fooled by time-of-day effects; prefer
  `min_samples` spanning a representative period.
