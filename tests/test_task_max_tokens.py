"""`RagSettings.task_max_tokens` and its wiring into the per-task
`ModuleConfig` builders (`default_judge_config`, `default_router_config`) —
these infra tasks (judge/router/contextualize/caption/entity_extraction)
previously left `max_tokens=None` (uncapped, provider default), unlike
chat/memory which are tuned via `agents.context.RagContext`."""

from modules.judge import default_judge_config
from modules.router import default_router_config
from settings import RagSettings
from task_type import TaskType


def test_task_max_tokens_has_a_default_for_every_previously_uncapped_task():
    settings = RagSettings(_env_file=None)
    for task in (
        TaskType.JUDGE,
        TaskType.ROUTER,
        TaskType.CONTEXTUALIZE,
        TaskType.CAPTION,
        TaskType.ENTITY_EXTRACTION,
    ):
        assert settings.task_max_tokens.get(task) is not None


def test_task_max_tokens_is_overridable_via_env(monkeypatch):
    monkeypatch.setenv("TASK_MAX_TOKENS", '{"judge": 999}')
    settings = RagSettings(_env_file=None)
    assert settings.task_max_tokens[TaskType.JUDGE] == 999


def test_default_judge_config_uses_task_max_tokens():
    config = default_judge_config()
    assert config.max_tokens == RagSettings(_env_file=None).task_max_tokens[TaskType.JUDGE]


def test_default_router_config_uses_task_max_tokens():
    config = default_router_config(None)
    assert config.max_tokens == RagSettings(_env_file=None).task_max_tokens[TaskType.ROUTER]
