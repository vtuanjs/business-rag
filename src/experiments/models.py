"""Typed shapes for experiments — the Pydantic models that ride in and out of
the `Experiment` row's JSON columns (`variants`, `guardrails`) and back the
`/admin/experiments` API. The DB stores these as opaque JSON (a variant set
is small, immutable once running, and always read whole); these models are
where they're validated and given names, per the "everything crossing a
boundary is a typed model" rule.
"""

from pydantic import BaseModel, Field


class VariantOverrides(BaseModel):
    """The subset of `agents.context.RagContext` a variant may override. Every
    field is optional — an unset field falls through to the base context the
    settings-driven default built. `chat_model_chain` is an opaque
    `list[str]` of `"<provider>:<model>"` ids supplied by the admin at
    creation time (from `GET /admin/evals/models`), so no business-domain
    code ever names a model — the model-routing-is-config rule holds even for
    an A/B arm that swaps the model."""

    chat_model_chain: list[str] | None = None
    chat_system_prompt: str | None = None
    chat_temperature: float | None = None


class Variant(BaseModel):
    """One arm of an experiment. `weight` is a relative share (the bucketer
    normalises across a variant set, so weights need not sum to 1);
    `key` is the stable label used in assignments, trace tags, and results."""

    key: str = Field(min_length=1, max_length=64)
    weight: float = Field(gt=0.0)
    overrides: VariantOverrides = Field(default_factory=VariantOverrides)


class CanaryGuard(BaseModel):
    """The metric ceilings the scheduled canary health check
    (`experiments.canary`) evaluates the candidate variant against. A breach
    of any set ceiling (once at least `min_samples` sessions have accrued)
    rolls the canary back; a clean check past `min_samples` promotes it. An
    unset ceiling is simply not checked. `min_retrieval_confidence` is a
    floor, not a ceiling — hence its own field name."""

    max_error_rate: float | None = None
    max_p95_latency_ms: float | None = None
    max_cost_usd_per_session: float | None = None
    min_retrieval_confidence: float | None = None
    min_samples: int = Field(default=20, ge=1)
    baseline_variant_key: str | None = None


class AppliedVariant(BaseModel):
    """What one running experiment resolved to for one chat turn — returned by
    `experiments.service.assign_running` so the caller can tag the turn's
    trace session (`experiment` score = `"<experiment_id>:<variant_key>"`)."""

    experiment_id: str
    experiment_name: str
    variant_key: str
    unit_id: str


class VariantResult(BaseModel):
    """Per-arm aggregate in an `ExperimentResults`. `exposure` is the count of
    distinct units bucketed into this arm (from `experiment_assignments`);
    `session_count`/score means/cost come from the tagged trace sessions."""

    variant_key: str
    exposure: int = 0
    session_count: int = 0
    scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    avg_cost_usd: float | None = None
    total_cost_usd: float | None = None


class ExperimentResults(BaseModel):
    """The full comparison an admin reads off `/admin/experiments/{id}/results`
    — one `VariantResult` per arm, computed live from
    `experiment_assignments` + `trace_spans`/`trace_scores`."""

    experiment_id: str
    name: str
    kind: str
    status: str
    variants: list[VariantResult] = Field(default_factory=list)
