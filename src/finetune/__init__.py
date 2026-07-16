"""Fine-tuning: export the approved training corpus into a provider-shaped
JSONL file and run a (simulated) training job that registers the resulting
model with the gateway.

The training run is simulated in this learning repo (no GPU/provider
credentials), but the surrounding pipeline is production-shaped — durable job
lifecycle, real training-file build + upload, gateway registration with a
derived price. See docs/mlops/ + ADR 0015 for how to swap the simulated
runner for a real provider.
"""

from finetune.export import TRAINING_FILE_PREFIX, build_training_file, is_positive
from finetune.jobs import (
    DEFAULT_HYPERPARAMS,
    count_exportable,
    create_finetune_job,
    result_model_id,
    run_finetune_job,
    spec_from_job,
)
from finetune.registry_sync import resync_finetuned_models

__all__ = [
    "DEFAULT_HYPERPARAMS",
    "TRAINING_FILE_PREFIX",
    "build_training_file",
    "count_exportable",
    "create_finetune_job",
    "is_positive",
    "result_model_id",
    "resync_finetuned_models",
    "run_finetune_job",
    "spec_from_job",
]
