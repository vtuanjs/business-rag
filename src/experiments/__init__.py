"""Online experimentation for the RAG chat path: A/B tests and canary
rollouts.

An experiment is a set of weighted *variants*, each an override block on the
per-turn `RagContext` (model chain, system prompt, temperature). A running
experiment is applied at one seam — `api.service.build_chat_state_and_context`
calls `assign_running_experiments` + `apply_overrides` — so no flow, node, or
module needs to know experiments exist. Each turn tags its trace session with
the variant, which is what lets results be computed live from the trace store
without a bespoke metrics pipeline (`experiments.service.experiment_results`).

A canary is the same machinery with an automated decision procedure layered
on top (`experiments.canary`): a scheduled health check promotes or rolls
back the candidate against a `CanaryGuard`. See docs/mlops/ and ADR 0014.
"""

from experiments.models import (
    AppliedVariant,
    CanaryGuard,
    ExperimentResults,
    Variant,
    VariantOverrides,
    VariantResult,
)
from experiments.service import (
    EXPERIMENT_SCORE_NAME,
    apply_overrides,
    assign_running_experiments,
    experiment_results,
    experiment_score_value,
    parse_variants,
)

__all__ = [
    "AppliedVariant",
    "CanaryGuard",
    "EXPERIMENT_SCORE_NAME",
    "ExperimentResults",
    "Variant",
    "VariantOverrides",
    "VariantResult",
    "apply_overrides",
    "assign_running_experiments",
    "experiment_results",
    "experiment_score_value",
    "parse_variants",
]
