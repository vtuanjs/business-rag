"""The experiment engine: resolve which running experiments apply to a chat
turn, layer their variant overrides onto the turn's `RagContext`, and compute
per-variant results from the trace store.

This module is the seam between the persisted `Experiment` rows (`storages`)
and the live request path (`api.service.build_chat_state_and_context` calls
`assign_running_experiments` + `apply_overrides`). It imports
`agents.context.RagContext` — the config object a variant overrides — the
same way `evals` does; that's a downward import (a feature package reading a
low-level config model), not a layering violation.
"""

import logging
from collections.abc import Sequence

from agents.context import RagContext
from experiments.assignment import assign
from experiments.models import (
    AppliedVariant,
    CanaryGuard,
    ExperimentResults,
    Variant,
    VariantOverrides,
    VariantResult,
)
from storages import Experiment, ExperimentStore, ExperimentUnitScope, TraceStore

logger = logging.getLogger(__name__)

# The CATEGORICAL `trace_scores` name each chat turn tags its session with,
# valued `"<experiment_id>:<variant_key>"` — the join key results/canary use
# to find the sessions a variant produced. One row per (experiment, turn); a
# turn in N experiments emits N of these.
EXPERIMENT_SCORE_NAME = "experiment"


def parse_variants(experiment: Experiment) -> list[Variant]:
    """Validate an experiment's raw JSON variant list into typed `Variant`s.
    A malformed variant set (shouldn't happen past creation validation) is
    logged and treated as no variants, so a bad row can't break the chat
    path."""
    try:
        return [Variant.model_validate(v) for v in experiment.variants]
    except Exception:
        logger.exception("experiment %s has an invalid variant set", experiment.id)
        return []


def parse_guard(experiment: Experiment) -> CanaryGuard:
    return CanaryGuard.model_validate(experiment.guardrails or {})


def variant_by_key(variants: Sequence[Variant], key: str) -> Variant | None:
    return next((v for v in variants if v.key == key), None)


def experiment_score_value(experiment_id: str, variant_key: str) -> str:
    return f"{experiment_id}:{variant_key}"


def _unit_id(experiment: Experiment, *, user_id: int | None, thread_id: str) -> str:
    if experiment.unit_scope == ExperimentUnitScope.THREAD or user_id is None:
        return f"thread:{thread_id}"
    return f"user:{user_id}"


async def assign_running_experiments(
    store: ExperimentStore, *, user_id: int | None, thread_id: str
) -> list[tuple[Variant, AppliedVariant]]:
    """For every RUNNING experiment, bucket this turn's unit into a variant
    and persist the (sticky) assignment. Returns the chosen `Variant` (for
    override application) paired with an `AppliedVariant` (for trace tagging).
    Best-effort: an experiment with no valid variants is skipped, and any
    store error is swallowed so experiments can never break a chat turn."""
    try:
        running = await store.list_running()
    except Exception:
        logger.exception("failed to read running experiments; skipping A/B for this turn")
        return []

    applied: list[tuple[Variant, AppliedVariant]] = []
    for experiment in running:
        variants = parse_variants(experiment)
        if not variants:
            continue
        unit_id = _unit_id(experiment, user_id=user_id, thread_id=thread_id)
        variant_key = assign(experiment.id, unit_id, variants)
        variant = variant_by_key(variants, variant_key)
        if variant is None:
            continue
        try:
            await store.record_assignment(
                experiment_id=experiment.id,
                unit_id=unit_id,
                variant_key=variant_key,
                session_id=None,
            )
        except Exception:
            logger.exception("failed to record assignment for experiment %s", experiment.id)
        applied.append(
            (
                variant,
                AppliedVariant(
                    experiment_id=experiment.id,
                    experiment_name=experiment.name,
                    variant_key=variant_key,
                    unit_id=unit_id,
                ),
            )
        )
    return applied


def _apply_one(context: RagContext, overrides: VariantOverrides) -> RagContext:
    update: dict = {}
    if overrides.chat_model_chain is not None:
        update["chat_model_chain"] = overrides.chat_model_chain
    if overrides.chat_system_prompt is not None:
        update["chat_system_prompt"] = overrides.chat_system_prompt
    if overrides.chat_temperature is not None:
        update["chat_temperature"] = overrides.chat_temperature
    return context.model_copy(update=update) if update else context


def apply_overrides(context: RagContext, chosen: Sequence[Variant]) -> RagContext:
    """Layer every chosen variant's overrides onto the base context, in order
    (a later experiment wins a field a earlier one also set — rare, but
    deterministic). Returns the base context unchanged when nothing applies."""
    for variant in chosen:
        context = _apply_one(context, variant.overrides)
    return context


async def experiment_results(
    experiment_store: ExperimentStore, trace_store: TraceStore, experiment: Experiment
) -> ExperimentResults:
    """Compute the per-variant comparison live: exposure from
    `experiment_assignments`, and session count / score means / cost from the
    trace sessions each variant tagged. Never mutates anything."""
    variants = parse_variants(experiment)
    exposure = await experiment_store.assignment_counts(experiment.id)

    results: list[VariantResult] = []
    for variant in variants:
        tag = experiment_score_value(experiment.id, variant.key)
        session_ids = await trace_store.session_ids_for_score(name=EXPERIMENT_SCORE_NAME, value=tag)
        scores = await trace_store.aggregate_scores_for_sessions(session_ids)
        cost_by_session = await trace_store.aggregate_for_sessions(session_ids)
        costs = [
            row["total_cost_usd"]
            for row in cost_by_session.values()
            if row.get("total_cost_usd") is not None
        ]
        total_cost = sum(costs) if costs else None
        avg_cost = (total_cost / len(costs)) if costs else None
        results.append(
            VariantResult(
                variant_key=variant.key,
                exposure=exposure.get(variant.key, 0),
                session_count=len(session_ids),
                scores=scores,
                avg_cost_usd=avg_cost,
                total_cost_usd=total_cost,
            )
        )

    return ExperimentResults(
        experiment_id=experiment.id,
        name=experiment.name,
        kind=str(experiment.kind),
        status=str(experiment.status),
        variants=results,
    )
