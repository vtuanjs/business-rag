# Production ML lifecycle (LLMOps)

This directory is the learning guide for the "production ML lifecycle" features — the block that was
originally deferred as *"needs real production traffic / a real on-call rotation"*. In this repo
they are **built end-to-end anyway**, with realistic (sometimes simulated) use cases, so you can
read a working implementation and lift the shapes into a real production system later.

Read this page first for the mental model, then the topic guides:

| Guide | What it covers | Code | Rationale |
|---|---|---|---|
| [ab-testing-and-canary.md](ab-testing-and-canary.md) | Split traffic across variants and measure; ship a candidate to a slice with auto-rollback | `src/experiments/` | [ADR 0014](../adr/0014-online-experiments-ab-and-canary.md) |
| [feedback-and-finetuning.md](feedback-and-finetuning.md) | Turn 👍/👎 + passed evals into a training corpus; run a fine-tune job | `src/feedback/`, `src/finetune/` | [ADR 0015](../adr/0015-feedback-to-finetuning-pipeline.md) |
| [drift-detection.md](drift-detection.md) | Catch silent quality/cost/latency regressions recent-vs-baseline | `src/observability/drift.py` | [ADR 0016](../adr/0016-drift-detection.md) |
| [incident-response-playbook.md](incident-response-playbook.md) | What to do when it breaks: symptoms → diagnosis → mitigation | — | — |

## The lifecycle, and where each piece fits

A production LLM app is a loop, not a launch:

```
        ┌──────────────────────────────────────────────────────────────┐
        │                                                                │
        ▼                                                                │
   deploy a change ──► measure it (A/B)  ──► roll it out safely (canary) │
        ▲                    │                        │                  │
        │                    ▼                        ▼                  │
   fine-tune ◄── curate ◄── collect feedback     watch for drift ───────┘
   (finetune)   (review)   (thumbs, evals)       (drift detection)
```

- **Observe everything first.** All of this is built on the observability layer already in the repo
  ([ADR 0008](../adr/0008-observability-in-app-otel-not-langfuse.md)): every chat turn is a trace
  session with spans and scores in Postgres. A/B results, canary health, and drift are all just
  *second reads* of that telemetry — none of them stands up a parallel metrics pipeline. **This is
  the single most important lesson to carry to a real project: instrument once, richly, and every
  later analysis is a query.**
- **Change behind an experiment, not a deploy.** A model/prompt/temperature change rides in as an
  A/B variant or a canary — config an admin flips, not a redeploy. The chat path has exactly one
  seam where a variant is applied (`api.service.build_chat_state_and_context`); nothing downstream
  knows experiments exist.
- **Close the loop with feedback.** 👍/👎 and passed eval cases are harvested into a reviewable
  training corpus. Approved examples become a fine-tune training file.
- **Never trust silence.** Drift detection compares recent metrics to a baseline and pages when
  quality/cost/latency moves, because nothing else will tell you.

## What's real vs. simulated (and why that's OK)

This is a learning repo with no live provider fine-tune credentials and (until you generate it) no
production traffic. So:

- **Real:** the data model, the durable job lifecycles, the deterministic assignment/bucketing, the
  trace-tag → results join, the drift math, the JSONL training-file export, the gateway registration
  + pricing of a fine-tuned model, every admin endpoint, and the tests.
- **Simulated:** the fine-tuning *compute* (a deterministic descending loss curve instead of a GPU),
  and — until you drive traffic — the input data (there are no real sessions to A/B or evaluate
  yet). Each guide calls out exactly what is simulated and precisely which function to replace to
  make it real (usually one function).

The point: the **shape** is production-grade. Dropping in a real fine-tune provider, or pointing
this at a live traffic stream, is a localized change, not a rewrite.

## Operating it (quick reference)

Background jobs are scheduled by Celery Beat in the one worker container (`just up-app`'s `worker`
service), with a startup catch-up in the FastAPI `lifespan`. Every job is also a manual one-off
recipe (needs `just up` for Postgres):

```bash
just canary-check      # evaluate RUNNING canaries once (also: Beat every 15 min)
just harvest-feedback  # fold feedback + passed evals into the training corpus (Beat daily)
just drift             # compute yesterday's drift report (Beat daily)
```

Admin surface (all under `/admin`, admin-gated): `experiments`, `training-data`, `finetune`, `drift`
— see each guide and the endpoint table in the root `CLAUDE.md`.

## Applying this to a real project

The order to adopt these in a greenfield production system:

1. **Observability first** — you cannot A/B, canary, or detect drift without per-request traces and
   scores. Get this right before anything else.
2. **Feedback capture** — add the 👍/👎 (and any implicit signal: copy, regenerate, abandonment)
   from day one; the corpus compounds.
3. **A/B + canary** — the moment you have two things to compare or one risky change to ship.
4. **Drift detection** — as soon as you have a baseline week of traffic.
5. **Fine-tuning** — last, and only when you have volume *and* a narrow, stable task where a tuned
   model beats prompt-engineering a frontier model. Most projects never need it; the pipeline being
   ready means the decision is data-driven, not blocked on plumbing.
