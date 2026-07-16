"""Fine-tuning job orchestration.

The training itself is *simulated* — this repo has no GPU and no provider
fine-tune credentials — but everything around it is real and shaped exactly
like a production integration would be, so swapping in a real provider is a
change to `_simulate_training` alone:

- a durable job row moves through the same lifecycle a real API exposes
  (`PENDING → PREPARING → RUNNING → SUCCEEDED/FAILED`);
- the training file is built from real approved examples and uploaded to the
  object store;
- on success the resulting model id is registered with the gateway
  (`ai_gateway.registry`) with a derived price, so its future traces carry a
  real `cost_usd` and it shows up wherever registered models are listed.

The simulated loss curve is deterministic (no RNG) so a job's metrics are
reproducible and testable.
"""

import logging
import math

from ai_gateway import FineTunedModelSpec, price_per_million, register_finetuned_model
from pkg.utils import naive_utcnow
from prompts.loader import load_prompt
from storages import (
    FineTuneJob,
    FineTuneJobStatus,
    FineTuneJobStore,
    ObjectStore,
    TrainingExampleStore,
)
from finetune.export import TRAINING_FILE_PREFIX, build_training_file, is_positive

logger = logging.getLogger(__name__)

DEFAULT_HYPERPARAMS = {"epochs": 3, "learning_rate": 1e-4}

# Price a fine-tuned model when its base model has no known price — a nominal
# "somewhat more than a small model" placeholder, USD per million tokens.
_FALLBACK_PRICE = (0.5, 1.5)
# A fine-tune typically costs a bit more per token than its base to serve.
_FINETUNE_PRICE_MULTIPLIER = 1.2


async def count_exportable(training_store: TrainingExampleStore) -> int:
    approved = await training_store.approved_for_export()
    return sum(1 for e in approved if is_positive(e))


async def create_finetune_job(
    job_store: FineTuneJobStore,
    training_store: TrainingExampleStore,
    *,
    base_model: str,
    suffix: str,
    created_by: int | None,
    hyperparams: dict | None = None,
) -> FineTuneJob:
    """Write the `PENDING` job row (the durable record the run advances). The
    actual build/train happens in `run_finetune_job`, dispatched separately —
    so a crash between creation and execution leaves a visible `PENDING` job,
    not a lost one."""
    dataset_size = await count_exportable(training_store)
    job = FineTuneJob(
        base_model=base_model,
        suffix=suffix,
        status=FineTuneJobStatus.PENDING,
        dataset_size=dataset_size,
        hyperparams=hyperparams or dict(DEFAULT_HYPERPARAMS),
        created_by=created_by,
    )
    return await job_store.create(job)


def result_model_id(base_model: str, suffix: str, job_id: str) -> str:
    """A provider-prefixed id for the fine-tuned model, unique per job. Mirrors
    the `provider:...` id shape the rest of the gateway uses (one colon after
    the provider), so it prices/traces like any other model id."""
    provider = base_model.split(":", 1)[0] if ":" in base_model else "finetune"
    return f"{provider}:ft-{suffix}-{job_id[:8]}"


def _derive_price(base_model: str) -> tuple[float, float]:
    base = price_per_million(base_model)
    if base is None:
        return _FALLBACK_PRICE
    return (base[0] * _FINETUNE_PRICE_MULTIPLIER, base[1] * _FINETUNE_PRICE_MULTIPLIER)


def _simulate_training(epochs: int, dataset_size: int) -> dict:
    """A deterministic descending loss curve. More data → a lower floor; more
    epochs → more points. Pure — no RNG, no clock — so the metrics are
    reproducible for a given (epochs, dataset_size)."""
    steps = max(1, epochs) * 10
    initial = 2.0
    floor = max(0.15, 1.0 - min(0.6, dataset_size / 200.0))
    loss_curve = [
        round((initial - floor) * math.exp(-3.0 * i / steps) + floor, 4) for i in range(steps)
    ]
    return {
        "final_loss": loss_curve[-1],
        "loss_curve": loss_curve,
        "steps": steps,
        "dataset_size": dataset_size,
    }


def spec_from_job(job: FineTuneJob) -> FineTunedModelSpec | None:
    """Reconstruct the gateway registration for a `SUCCEEDED` job — used both
    at completion and by the startup re-sync (`finetune.registry_sync`)."""
    if job.result_model_id is None:
        return None
    price = job.metrics.get("price_per_million") or list(_derive_price(job.base_model))
    return FineTunedModelSpec(
        model_id=job.result_model_id,
        base_model=job.base_model,
        input_price_per_million=float(price[0]),
        output_price_per_million=float(price[1]),
    )


async def run_finetune_job(
    job_id: str,
    *,
    job_store: FineTuneJobStore,
    training_store: TrainingExampleStore,
    object_store: ObjectStore,
) -> FineTuneJob | None:
    """Advance a job through its full lifecycle. Idempotent-ish: re-running a
    SUCCEEDED job would rebuild from whatever is still approved — callers only
    dispatch this once per job. Returns the final job row (or None if the id
    is unknown)."""
    job = await job_store.get(job_id)
    if job is None:
        return None

    await job_store.update(job_id, status=FineTuneJobStatus.PREPARING, started_at=naive_utcnow())

    approved = await training_store.approved_for_export()
    system_prompt = load_prompt("chat").prompt
    payload, included = build_training_file(approved, system_prompt=system_prompt)
    if not included:
        return await job_store.update(
            job_id,
            status=FineTuneJobStatus.FAILED,
            error="no approved positive training examples to fine-tune on",
            ended_at=naive_utcnow(),
        )

    key = f"{TRAINING_FILE_PREFIX}{job_id}.jsonl"
    await object_store.put(key, payload, content_type="application/jsonl")
    await job_store.update(
        job_id,
        status=FineTuneJobStatus.RUNNING,
        dataset_size=len(included),
        training_file_key=key,
    )

    epochs = int(job.hyperparams.get("epochs", DEFAULT_HYPERPARAMS["epochs"]))
    metrics = _simulate_training(epochs, len(included))
    price = _derive_price(job.base_model)
    metrics["price_per_million"] = list(price)
    model_id = result_model_id(job.base_model, job.suffix, job_id)

    register_finetuned_model(
        FineTunedModelSpec(
            model_id=model_id,
            base_model=job.base_model,
            input_price_per_million=price[0],
            output_price_per_million=price[1],
        )
    )
    await training_store.mark_exported(included)

    return await job_store.update(
        job_id,
        status=FineTuneJobStatus.SUCCEEDED,
        result_model_id=model_id,
        metrics=metrics,
        ended_at=naive_utcnow(),
    )
