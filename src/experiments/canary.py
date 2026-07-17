"""The automated canary decision procedure.

A canary experiment ships a candidate variant to a small slice of traffic
behind a `CanaryGuard` of metric ceilings. This job — run on a schedule
(`experiments.tasks`, a Hatchet cron) — is what makes it a *canary* rather than
just a small A/B: it watches the candidate arm's live health and, once enough
sessions have accrued, either **promotes** it (clean) or **rolls it back**
(a ceiling breached), transitioning the experiment out of `RUNNING` and
paging via `observability.alerts`.

The decision is edge-triggered on the `RUNNING → terminal` status change:
`set_status` moves the experiment off `RUNNING`, so a second racing worker (or
the next tick) sees it's no longer running and does nothing — the alert fires
exactly once per verdict, no dedup bookkeeping needed. Promotion here means
"the experiment is marked `PROMOTED` and a human/pipeline should now roll the
candidate config out as the default" — this job deliberately does not rewrite
`Settings` itself (that's a config/deploy action), it renders the verdict.
"""

import logging

from experiments.models import CanaryGuard, Variant
from experiments.service import (
    EXPERIMENT_SCORE_NAME,
    experiment_score_value,
    parse_guard,
    parse_variants,
)
from observability.alerts import send_alert
from storages import ExperimentKind, ExperimentStatus
from storages.providers import get_experiment_store, get_trace_store

logger = logging.getLogger(__name__)


def _candidate_and_baseline(
    variants: list[Variant], guard: CanaryGuard
) -> tuple[Variant | None, Variant | None]:
    """The candidate is the arm under test; the baseline is the control it's
    replacing. If the guard names a baseline, honour it and take the candidate
    as the other arm; otherwise assume the canary convention — the
    smallest-weight arm is the candidate (the "small slice"), the largest is
    the baseline."""
    if len(variants) < 2:
        return (None, None)
    if guard.baseline_variant_key is not None:
        baseline = next((v for v in variants if v.key == guard.baseline_variant_key), None)
        candidate = next((v for v in variants if v.key != guard.baseline_variant_key), None)
        return (candidate, baseline)
    ordered = sorted(variants, key=lambda v: v.weight)
    return (ordered[0], ordered[-1])


def evaluate_guard(
    guard: CanaryGuard,
    *,
    latency: dict[str, float],
    scores: dict[str, dict[str, float]],
    avg_cost_usd: float | None,
) -> list[str]:
    """Return a list of human-readable breach reasons (empty ⇒ healthy).
    A ceiling that isn't set is not checked; a floor (`min_*`) breaches when
    the observed value is below it."""
    breaches: list[str] = []
    if guard.max_error_rate is not None and latency["error_rate"] > guard.max_error_rate:
        breaches.append(f"error_rate {latency['error_rate']:.3f} > max {guard.max_error_rate:.3f}")
    if (
        guard.max_p95_latency_ms is not None
        and latency["p95_duration_ms"] > guard.max_p95_latency_ms
    ):
        breaches.append(
            f"p95_latency_ms {latency['p95_duration_ms']:.0f} > max {guard.max_p95_latency_ms:.0f}"
        )
    if (
        guard.max_cost_usd_per_session is not None
        and avg_cost_usd is not None
        and avg_cost_usd > guard.max_cost_usd_per_session
    ):
        breaches.append(
            f"cost/session {avg_cost_usd:.4f} > max {guard.max_cost_usd_per_session:.4f}"
        )
    if guard.min_retrieval_confidence is not None:
        rc = scores.get("retrieval_confidence", {}).get("mean")
        if rc is not None and rc < guard.min_retrieval_confidence:
            breaches.append(
                f"retrieval_confidence {rc:.3f} < min {guard.min_retrieval_confidence:.3f}"
            )
    return breaches


async def evaluate_canaries() -> list[dict]:
    """Evaluate every RUNNING canary once and act on the verdict. Returns a
    per-experiment summary (for logging/tests). Best-effort throughout — a
    single bad experiment is logged and skipped, never raised, so it can't
    stall the others or the scheduler."""
    summaries: list[dict] = []
    async with get_experiment_store() as experiment_store:
        running = await experiment_store.list_running()
        canaries = [e for e in running if e.kind == ExperimentKind.CANARY]

        for experiment in canaries:
            try:
                summary = await _evaluate_one(experiment_store, experiment)
            except Exception:
                logger.exception("canary evaluation failed for experiment %s", experiment.id)
                continue
            summaries.append(summary)
    return summaries


async def _evaluate_one(experiment_store, experiment) -> dict:
    variants = parse_variants(experiment)
    guard = parse_guard(experiment)
    candidate, baseline = _candidate_and_baseline(variants, guard)
    if candidate is None:
        return {"experiment_id": experiment.id, "verdict": "skipped", "reason": "no candidate"}

    tag = experiment_score_value(experiment.id, candidate.key)
    async with get_trace_store() as trace_store:
        session_ids = await trace_store.session_ids_for_score(name=EXPERIMENT_SCORE_NAME, value=tag)
        latency = await trace_store.latency_stats_for_sessions(session_ids)
        scores = await trace_store.aggregate_scores_for_sessions(session_ids)
        cost_by_session = await trace_store.aggregate_for_sessions(session_ids)

    sample_count = len(session_ids)
    if sample_count < guard.min_samples:
        return {
            "experiment_id": experiment.id,
            "verdict": "waiting",
            "samples": sample_count,
            "needed": guard.min_samples,
        }

    costs = [
        row["total_cost_usd"]
        for row in cost_by_session.values()
        if row.get("total_cost_usd") is not None
    ]
    avg_cost = (sum(costs) / len(costs)) if costs else None
    breaches = evaluate_guard(guard, latency=latency, scores=scores, avg_cost_usd=avg_cost)

    if breaches:
        await experiment_store.set_status(experiment.id, ExperimentStatus.ROLLED_BACK, decided=True)
        send_alert(
            "canary_rollback",
            {
                "experiment": experiment.name,
                "experiment_id": experiment.id,
                "candidate_variant": candidate.key,
                "samples": sample_count,
                "breaches": breaches,
            },
        )
        return {"experiment_id": experiment.id, "verdict": "rolled_back", "breaches": breaches}

    await experiment_store.set_status(experiment.id, ExperimentStatus.PROMOTED, decided=True)
    send_alert(
        "canary_promoted",
        {
            "experiment": experiment.name,
            "experiment_id": experiment.id,
            "candidate_variant": candidate.key,
            "baseline_variant": baseline.key if baseline else None,
            "samples": sample_count,
        },
    )
    return {"experiment_id": experiment.id, "verdict": "promoted", "samples": sample_count}
