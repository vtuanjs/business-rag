"""Tests for input-size tier escalation: ai_gateway.weight_resolver and
TutorSettings.model_chain_for's char-to-token conversion."""

from ai_gateway.model_tier import ModelTier
from ai_gateway.weight_resolver import escalate_for_input_size
from settings import TutorSettings
from task_type import TaskType


def test_escalate_for_input_size_stays_on_base_tier_below_threshold():
    assert escalate_for_input_size(ModelTier.LIGHT, 500, 1000) == ModelTier.LIGHT


def test_escalate_for_input_size_bumps_one_tier_at_threshold():
    assert escalate_for_input_size(ModelTier.LIGHT, 1000, 1000) == ModelTier.STANDARD


def test_escalate_for_input_size_caps_at_heavy():
    assert escalate_for_input_size(ModelTier.HEAVY, 10_000, 1000) == ModelTier.HEAVY


def test_model_chain_for_escalates_on_estimated_tokens_not_raw_chars():
    # CHARS_PER_TOKEN_ESTIMATE is 4, so the default 1000-token threshold is
    # crossed at 4000 chars, not 1000 — model_chain_for must convert chars
    # to the same token estimate the gateway itself uses for context-window
    # narrowing, not compare raw char counts against a token threshold.
    settings = TutorSettings(_env_file=None, task_weights={TaskType.HINT: ModelTier.LIGHT})

    below = settings.model_chain_for(TaskType.HINT, input_chars=1000)
    at_threshold = settings.model_chain_for(TaskType.HINT, input_chars=4000)

    light_chain = settings.model_chain_for(TaskType.HINT, input_chars=0)
    assert below == light_chain
    assert at_threshold != light_chain
