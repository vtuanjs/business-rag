"""Model tiers: a task's "weight" class, each backed by its own fallback chain.

Rather than pinning a model chain directly to every task, each task is
assigned a tier (how much model strength it needs) and each tier owns a
chain. Bumping a task's weight, or retuning what a tier resolves to, is a
config change — never a code change.
"""

from enum import Enum


class ModelTier(str, Enum):
    LIGHT = "light"
    STANDARD = "standard"
    HEAVY = "heavy"


class ModelChainName(str, Enum):
    """Keys of `Settings.model_chains` — the single place every fallback
    chain in the gateway is declared. The three `ModelTier` values (a task's
    weight resolves to whichever chain shares that name) plus two tasks
    bespoke enough to need their own chain rather than share a tier's
    (ESCALATION, ROUTER — see `model_chains`' docstring for why), plus the
    chain any task/tier falls back to when unset (DEFAULT). A `ModelTier`
    member and the `ModelChainName` member of the same name compare and hash
    equal (both are plain `str` underneath), so `model_chains.get(some_tier)`
    works directly without converting between the two enums."""

    LIGHT = "light"
    STANDARD = "standard"
    HEAVY = "heavy"
    ESCALATION = "escalation"
    ROUTER = "router"
    DEFAULT = "default"
