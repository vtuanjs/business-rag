"""`modules.entity_merge.EntityMergeModule` — combines two entities'
descriptions into one, called from `PostgresEntityStore.
merge_duplicate_entities` when an admin merge (`POST /admin/entity-aliases`)
collapses two rows sharing a document."""

from modules.entity_merge import (
    EntityMergeInput,
    EntityMergeModule,
    EntityMergeOutput,
    default_entity_merge_config,
)


class ScriptedGateway:
    """Returns scripted replies in order, one per `chat` call — mirrors the
    stub in `tests/test_ingestion_expand.py`/`tests/test_tool_router.py`."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def test_entity_merge_module_combines_both_descriptions():
    gateway = ScriptedGateway(
        [EntityMergeOutput(description="A relational database that also supports JSON.")]
    )
    module = EntityMergeModule(default_entity_merge_config(), gateway=gateway)

    result = await module.run(
        EntityMergeInput(
            name="Postgres",
            description_a="A relational database system.",
            description_b="Also supports JSON documents.",
        )
    )

    assert result.description == "A relational database that also supports JSON."
    # Both source descriptions reached the model — nothing silently dropped.
    rendered = module.render_input(
        EntityMergeInput(
            name="Postgres",
            description_a="A relational database system.",
            description_b="Also supports JSON documents.",
        )
    )
    assert "A relational database system." in rendered
    assert "Also supports JSON documents." in rendered
