"""Feedback loops: harvest production signal (thumbs feedback, passed eval
cases) into a curated `TrainingExample` corpus for review and, eventually,
fine-tuning.

The capture side (a thumbs rating on a message) already lives in
`api`/`storages`; this package is the *fold* — the previously-deferred step
that turns captured signal into training data. See `feedback.harvest` for the
sources and dedup rules, and docs/mlops/ + ADR 0015 for the pipeline.
"""

from feedback.harvest import (
    HARVEST_LOOKBACK_DAYS,
    eval_dedupe_key,
    feedback_dedupe_key,
    harvest_eval_passes,
    harvest_feedback,
    pair_from_history,
)

__all__ = [
    "HARVEST_LOOKBACK_DAYS",
    "eval_dedupe_key",
    "feedback_dedupe_key",
    "harvest_eval_passes",
    "harvest_feedback",
    "pair_from_history",
]
