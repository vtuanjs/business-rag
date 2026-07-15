"""Tests for the consolidated ai_gateway.settings.Settings.model_chains dict
— the single place every fallback chain in the gateway is declared (tiers +
escalation/router/default), replacing the four separate fields it used to
be split across."""

import pytest
from pydantic import ValidationError

from ai_gateway.model_tier import ModelChainName, ModelTier
from ai_gateway.settings import Settings
from ai_gateway.settings import get_settings as get_gateway_settings
from settings import TutorSettings
from task_type import TaskType


def test_model_chain_name_and_model_tier_of_the_same_name_look_up_the_same_entry():
    # TutorSettings.model_chain_for relies on this: a ModelTier can index
    # straight into a dict keyed by ModelChainName, no conversion needed.
    d = {ModelChainName.LIGHT: ["x"]}
    assert d.get(ModelTier.LIGHT) == ["x"]


def test_unset_default_chain_aliases_to_standard():
    settings = Settings(_env_file=None)
    assert (
        settings.model_chains[ModelChainName.DEFAULT]
        == settings.model_chains[ModelChainName.STANDARD]
    )


def test_explicit_default_chain_is_not_overwritten():
    settings = Settings(
        _env_file=None, model_chains={ModelChainName.DEFAULT: ["openrouter:openai/gpt-4o"]}
    )
    assert settings.model_chains[ModelChainName.DEFAULT] == ["openrouter:openai/gpt-4o"]


def test_overriding_one_chain_leaves_every_other_chain_at_its_default():
    # pydantic-settings normally replaces a dict field wholesale on override
    # — Settings._merge_model_chains must merge per-key instead, so a
    # MODEL_CHAINS override naming only "heavy" doesn't wipe out
    # light/standard/escalation/router/default.
    defaults = Settings(_env_file=None).model_chains
    overridden = Settings(
        _env_file=None, model_chains={"heavy": ["openrouter:openai/gpt-4o"]}
    ).model_chains

    assert overridden[ModelChainName.HEAVY] == ["openrouter:openai/gpt-4o"]
    for name in ModelChainName:
        if name is not ModelChainName.HEAVY:
            assert overridden[name] == defaults[name]


def test_overriding_with_a_model_chain_name_member_key_merges_the_same_way():
    # A caller can pass ModelChainName members directly (as tests/code do),
    # not just plain JSON string keys (as an env var does) — both must
    # normalize to the same merge.
    overridden = Settings(_env_file=None, model_chains={ModelChainName.ROUTER: ["x"]}).model_chains
    assert overridden[ModelChainName.ROUTER] == ["x"]
    assert (
        overridden[ModelChainName.LIGHT]
        == Settings(_env_file=None).model_chains[ModelChainName.LIGHT]
    )


def test_unrecognized_chain_name_in_an_override_raises_instead_of_being_dropped():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_chains={"heavey": ["openrouter:openai/gpt-4o"]})


def test_every_chain_name_has_a_non_empty_default_chain():
    settings = Settings(_env_file=None)
    for name in ModelChainName:
        assert settings.model_chains.get(name), f"{name} has no default chain"


def test_task_model_chains_pulls_escalation_and_router_from_model_chains():
    # TutorSettings.task_model_chains' default_factory reads the process-wide
    # cached gateway Settings singleton (get_gateway_settings()), not a fresh
    # instance — compare against that same singleton rather than a
    # differently-constructed Settings(_env_file=None), which could
    # legitimately diverge under a real .env.
    tutor_settings = TutorSettings(_env_file=None)
    gateway_settings = get_gateway_settings()
    assert (
        tutor_settings.task_model_chains[TaskType.ESCALATION]
        == gateway_settings.model_chains[ModelChainName.ESCALATION]
    )
    assert (
        tutor_settings.task_model_chains[TaskType.ROUTER]
        == gateway_settings.model_chains[ModelChainName.ROUTER]
    )
