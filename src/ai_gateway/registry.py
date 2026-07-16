"""A process-wide registry for fine-tuned models produced at runtime.

The `Model`/`MODEL_PRICING_USD_PER_MILLION`/`MODEL_CAPABILITIES` tables in
this package are *static* — they describe the models this codebase ships
knowing about. A fine-tuned model, by definition, doesn't exist until a
training job produces it (`finetune.jobs`), so it can't be an enum member
authored ahead of time. This registry is the seam that lets such a model be
*registered* after training and then priced/traced like any other model,
without a code change or a redeploy.

Deliberately narrow: it does **not** make a fine-tuned model routable on its
own (a real one still needs provider credentials + an entry in a
`MODEL_CHAINS` chain, per the model-routing-is-config rule). What it does
give a registered model is a price (so its `MODEL_ATTEMPT` spans carry a real
`cost_usd`) and declared capabilities. In this learning repo the training
itself is simulated, so a registered model is observability-complete but not
actually callable against a live provider — see `docs/mlops/`.

Standalone within `ai_gateway`: imports nothing but stdlib. The store of
truth for what's registered is process-local (a module dict); persisting it
across restarts is `finetune`'s job — it re-registers every `SUCCEEDED`
`FineTuneJob` at startup (`finetune.registry_sync`), so the durable record
lives in `finetune_jobs`, not here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FineTunedModelSpec:
    """Everything the gateway needs to know about a registered fine-tuned
    model. `model_id` is the full `"<provider>:<model>"` id. Prices are
    USD-per-million-tokens, matching `pricing.MODEL_PRICING_USD_PER_MILLION`."""

    model_id: str
    base_model: str
    input_price_per_million: float
    output_price_per_million: float
    context_window: int | None = None
    supports_tools: bool = True
    supports_vision: bool = False


_REGISTRY: dict[str, FineTunedModelSpec] = {}


def register_finetuned_model(spec: FineTunedModelSpec) -> None:
    """Register (or overwrite) a fine-tuned model by its id. Idempotent — a
    re-registration (e.g. the startup re-sync) simply replaces the entry."""
    _REGISTRY[spec.model_id] = spec


def get_finetuned_model(model_id: str) -> FineTunedModelSpec | None:
    return _REGISTRY.get(model_id)


def registered_model_ids() -> list[str]:
    return sorted(_REGISTRY)


def clear_registry() -> None:
    """Reset the registry — for tests, so one test's registration can't leak
    into another (the registry is process-global by design)."""
    _REGISTRY.clear()
