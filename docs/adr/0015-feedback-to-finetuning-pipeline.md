# 0015 — Feedback → training-data → fine-tuning pipeline

## Context

The app already *captures* thumbs feedback on chat messages (a `chat_message_feedback` row), but
that was the whole of it — the LLMOps loop that closes feedback back into an improved model was
explicitly deferred ("folding captured feedback into an eval/training set is a separate,
not-yet-built step"). Two things were missing: a **curation step** that turns raw signal into
reviewable training data, and a **fine-tuning step** that consumes it. Neither is useful without
real volume, but both are worth building end-to-end so the shape is real and the last mile (a real
GPU/provider) is a drop-in.

## Decision

Two packages, one corpus table, one job table.

**`feedback` (harvest).** A scheduled, idempotent job folds two ground-truth sources into a
`TrainingExample` corpus:

- Thumbs feedback — a 👍 on an assistant message is a candidate *positive*, a 👎 a *negative* (kept
  for error analysis, never trained on). The message text isn't on the feedback row (messages live
  in LangGraph's checkpointer), so a `history_provider` resolves it; that's injected, which keeps
  the harvester unit-testable offline.
- Passed eval cases — a case that passed `answer_correct` is a gold (question, expected_answer) pair
  by construction, harvested directly.

Every write is idempotent on a deterministic `dedupe_key`, so re-running the harvest over
overlapping windows never duplicates, and never clobbers a human review decision. Harvested rows
land `PENDING`; an admin approves/rejects them over `/admin/training-data`.

**`finetune` (train).** `finetune.export` builds a provider-shaped JSONL training file
(chat-completions format) from *approved, positive* examples — filtering negatives in code, not
relying on the reviewer, because "never train the model to imitate a 👎" is a safety property.
`finetune.jobs` runs a durable job through the lifecycle a real provider API exposes
(`PENDING → PREPARING → RUNNING → SUCCEEDED/FAILED`): it builds and uploads the file to the object
store, **simulates** the training loop (a deterministic descending loss curve — no GPU in this
repo), and on success registers the resulting model id with the gateway.

**Gateway registration.** A fine-tuned model can't be a static `Model` enum member — it doesn't
exist until training produces it. So `ai_gateway.registry` is a small runtime registry the gateway's
pricing consults as a fallback: a registered model carries a derived price (base model × a
multiplier), so its `MODEL_ATTEMPT` spans show a real `cost_usd`. The registry is process-local; the
durable record is `finetune_jobs`, which the API re-registers from at startup
(`finetune.registry_sync`).

## Consequences

- The whole loop is real except the training compute: the JSONL file is genuine and could be handed
  to OpenAI/Together/Fireworks unchanged; swapping the simulated runner for a real provider is a
  change to `finetune.jobs._simulate_training` alone, behind the same job lifecycle.
- Curation is human-gated by design: harvesting never auto-approves, and export only reads
  `APPROVED` rows, so a bad 👍 can't silently end up in a training set.
- A registered fine-tuned model is priced/observable but **not automatically routable**: making it
  serve real traffic still requires provider credentials + adding its id to a `MODEL_CHAINS` chain
  (or an A/B variant, ADR 0014) — a deliberate config step, not a side effect of a training job.
- Deliberately not built: automated data-quality filtering (dedup-by-semantic-similarity, toxicity
  screening of harvested completions beyond the existing guardrails), train/validation splitting,
  and evaluation of the fine-tuned model against the golden set as a release gate. The last one is
  the natural next link — a `SUCCEEDED` job → an `EvalRun` against `eval_suites` before promotion.

See `docs/mlops/feedback-and-finetuning.md` for the operator's walkthrough.
