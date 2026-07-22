"""Combines two knowledge-graph entities' descriptions into one when an admin
merge collapses two rows sharing a document (`storages.postgres.
PostgresEntityStore.merge_duplicate_entities`) — so consolidating a naming
correction (e.g. "Postgres"/"PostgreSQL") keeps both descriptions' facts
instead of the duplicate's silently being discarded.
"""

from pydantic import BaseModel

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt
from settings import get_settings
from task_type import TaskType

DEFAULT_ENTITY_MERGE_PROMPT = load_prompt("entity_merge").prompt


class EntityMergeInput(BaseModel):
    name: str
    description_a: str
    description_b: str


class EntityMergeOutput(BaseModel):
    description: str


class EntityMergeModule(BaseModule[EntityMergeInput, EntityMergeOutput]):
    output_schema = EntityMergeOutput

    def render_input(self, data: EntityMergeInput) -> str:
        return (
            f"Entity: {data.name}\n\n"
            f"Description A:\n{data.description_a}\n\n"
            f"Description B:\n{data.description_b}"
        )


def default_entity_merge_config() -> ModuleConfig:
    settings = get_settings()
    return ModuleConfig(
        system_prompt=DEFAULT_ENTITY_MERGE_PROMPT,
        temperature=0.0,
        model_chain=settings.model_chain_for(TaskType.ENTITY_MERGE),
        max_tokens=settings.task_max_tokens.get(TaskType.ENTITY_MERGE),
    )
