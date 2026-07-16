# Feedback loops and fine-tuning

> Code: `src/feedback/`, `src/finetune/` · Rationale: [ADR 0015](../adr/0015-feedback-to-finetuning-pipeline.md)

## The idea

The most valuable training data a deployed LLM app has is its own production signal: which answers
users liked (👍), which they didn't (👎), and which the eval suite already certified as correct.
The loop is: **capture → curate → export → fine-tune → evaluate → (maybe) promote.** This repo
builds every link; the training compute is the only simulated part.

```
👍/👎 feedback ─┐
               ├─► harvest ─► TrainingExample (PENDING) ─► admin review ─► APPROVED
passed evals ──┘                                                             │
                                                                             ▼
                                                    build JSONL ─► fine-tune job ─► registered model
```

## How it's wired here

### Capture (already existed)

A thumbs rating is a `chat_message_feedback` row keyed on `(thread_id, message_index)` — the only
per-message address the repo has, since messages live in LangGraph's checkpointer. That capture was
already here; what was missing (and is now built) is everything downstream.

### Harvest (`feedback.harvest`)

A scheduled, idempotent job folds two ground-truth sources into `TrainingExample` rows:

- **Thumbs** — 👍 → a positive candidate, 👎 → a negative (kept for analysis, never trained on). The
  message *text* isn't on the feedback row, so a `history_provider` resolves the thread's messages
  (`pair_from_history` pairs the rated assistant message with its preceding user turn). The provider
  is injected — `feedback.tasks.harvest_all` wires the real Postgres-checkpointer-backed one
  (`agents.checkpointer`), tests pass a fake — which is what keeps the harvester unit-testable with
  no DB.
- **Passed evals** — a case that passed `answer_correct` is a gold (question, `expected_answer`)
  pair by construction; harvested directly.

Idempotency is on a deterministic `dedupe_key` (`feedback:<thread>:<idx>`, `eval:<run>:<case>`), and
`upsert` never overwrites a human review decision — so the daily job can re-scan overlapping windows
safely.

### Review

Harvested rows land `PENDING`. An admin approves/rejects over `/admin/training-data` (`PATCH` sets
`APPROVED`/`REJECTED`). Nothing auto-approves — a bad 👍 can't sneak into a training set.

### Export (`finetune.export`)

`build_training_file` serializes **approved, positive** examples to JSONL in chat-completions format
(`{"messages": [system, user, assistant]}`) — the format every major fine-tune API accepts.
Negatives are filtered *in code*, not left to the reviewer, because "never train the model to
imitate a 👎" is a safety invariant.

### Train (`finetune.jobs`)

A `FineTuneJob` moves through the same lifecycle a real provider exposes
(`PENDING → PREPARING → RUNNING → SUCCEEDED/FAILED`). It builds + uploads the training file to the
object store, **simulates** training (`_simulate_training` — a deterministic descending loss curve),
and on success registers the resulting model id with the gateway.

### Register (`ai_gateway.registry`)

A fine-tuned model can't be a static `Model` enum member (it doesn't exist until trained), so the
gateway keeps a small runtime registry that its pricing consults as a fallback. A registered model
gets a derived price (base × 1.2), so its `MODEL_ATTEMPT` spans carry a real `cost_usd`. The registry
is process-local; the durable record is `finetune_jobs`, which the API re-registers from at startup
(`finetune.registry_sync`).

## Operating it

```bash
just harvest-feedback                 # fold feedback + passed evals into the queue (Beat runs daily)
curl /admin/training-data?status=PENDING -H "Authorization: Bearer $ADMIN"     # review queue
curl -X PATCH /admin/training-data/$ID -d '{"status": "APPROVED"}'             # approve one
curl -X POST /admin/training-data/harvest                                      # harvest now, inline
```

Kick off a (simulated) fine-tune over the approved corpus:

```bash
curl -X POST /admin/finetune -d '{"base_model": "openai:openai/gpt-4o", "suffix": "support-v1"}'
curl /admin/finetune/$JOB_ID        # watch PENDING → ... → SUCCEEDED, result_model_id, loss curve
```

The Celery worker (`just up` starts one) runs the job. On success, `result_model_id` (e.g.
`openai:ft-support-v1-ab12cd34`) is registered and prices like any other model.

## Simulated vs. real

- **Real:** harvesting, dedup, review gating, the JSONL export (hand it to OpenAI/Together
  unchanged), the durable job lifecycle, object-store upload, gateway registration + pricing.
- **Simulated:** the training compute — `finetune.jobs._simulate_training` returns a plausible loss
  curve instead of calling a GPU. **This one function is the entire seam to a real provider.**

## Taking it to production

- **Replace `_simulate_training`** with a call to your provider's fine-tune API: upload
  `training_file_key`'s bytes, poll the provider job, and record the real returned model id +
  metrics. The surrounding lifecycle, review gate, and registration don't change.
- **Gate promotion on evals.** The strongest next link: after a job `SUCCEEDED`, auto-trigger an
  `EvalRun` (the golden set already exists) against the new model and only surface it for promotion
  if it clears `CRITERION_THRESHOLDS`. Then promote via an A/B/canary (ADR 0014), not a blind swap.
- **Data quality.** Add semantic-dedup and toxicity screening of harvested completions before they
  hit the review queue; add train/validation splitting in `export`.
- **Decide if you even need it.** Fine-tuning earns its keep on narrow, stable, high-volume tasks.
  For most RAG assistants, better retrieval + prompt engineering on a frontier model wins. The value
  of this pipeline is that the decision is data-driven and unblocked, not that you must use it.
