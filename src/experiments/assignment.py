"""Deterministic, sticky variant bucketing.

Assignment is a *pure function* of a seed string (the experiment id + the
unit's id) and the variant weights — no randomness, no clock. That's what
makes an assignment reproducible (the same unit always lands in the same arm
without a DB read) and testable. The persisted `ExperimentAssignment` row
(`storages`) exists for exposure counts and audit, not to *decide* the arm —
it would recompute the same answer anyway.

The hash (SHA-256 of `"<experiment_id>:<unit_id>"`, first 8 bytes → a float
in [0, 1)) is salted by the experiment id so the same user doesn't correlate
across experiments (a user unlucky enough to be in every treatment arm would
otherwise be a confound).
"""

import hashlib
from collections.abc import Sequence

from experiments.models import Variant


def bucket_fraction(seed: str) -> float:
    """Map an arbitrary seed to a stable fraction in [0, 1)."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    # First 8 bytes as an unsigned 64-bit int, scaled to [0, 1).
    return int.from_bytes(digest[:8], "big") / 2**64


def assign(experiment_id: str, unit_id: str, variants: Sequence[Variant]) -> str:
    """Return the `key` of the variant this unit falls into. Weights are
    normalised across the set, so they needn't sum to 1. Raises `ValueError`
    on an empty variant set (a running experiment always has ≥1)."""
    if not variants:
        raise ValueError("cannot assign against an empty variant set")
    total = sum(v.weight for v in variants)
    point = bucket_fraction(f"{experiment_id}:{unit_id}") * total
    cumulative = 0.0
    for variant in variants:
        cumulative += variant.weight
        if point < cumulative:
            return variant.key
    # Floating-point spillover at the very top of the range — the last arm.
    return variants[-1].key
