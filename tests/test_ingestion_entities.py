"""`ingestion.entities.extract_entities`/`build_entity_rows`: one extraction
call per chunk, best-effort (a failing chunk contributes nothing but never
raises), entities deduped by `(name, type)` within a document, relations
resolved against that dedup map."""

from ingestion.chunk import ChunkRecord
from ingestion.entities import (
    _ExtractedEntity,
    _ExtractedRelation,
    _EntityExtractionOutput,
    build_entity_rows,
    extract_entities,
)


class ScriptedGateway:
    """Returns scripted replies in order, one per `chat` call — mirrors the
    stub used in `tests/test_tool_router.py`."""

    def __init__(self, replies):
        self.replies = list(replies)

    async def chat(self, messages, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _chunk(ordinal: int, text: str) -> ChunkRecord:
    return ChunkRecord(ordinal=ordinal, text=text)


async def test_extract_entities_dedupes_across_chunks_and_resolves_relations():
    chunk_one = _EntityExtractionOutput(
        entities=[
            _ExtractedEntity(name="Ada Lovelace", type="PERSON", description="Mathematician"),
            _ExtractedEntity(name="Acme Corp", type="ORGANIZATION", description=None),
        ],
        relations=[
            _ExtractedRelation(source="Ada Lovelace", target="Acme Corp", relation="works at"),
        ],
    )
    chunk_two = _EntityExtractionOutput(
        entities=[
            # Same entity re-mentioned in a second chunk — should dedupe to one row.
            _ExtractedEntity(name="ada lovelace", type="person", description=None),
            _ExtractedEntity(name="Babbage Inc", type="ORGANIZATION", description=None),
        ],
        relations=[
            _ExtractedRelation(source="ada lovelace", target="Babbage Inc", relation="founded"),
        ],
    )
    gateway = ScriptedGateway([chunk_one, chunk_two])
    chunks = [
        _chunk(0, "Ada Lovelace worked at Acme Corp."),
        _chunk(1, "Ada Lovelace founded Babbage Inc."),
    ]

    entity_records, relation_records = await extract_entities(
        chunks, document_title="Bio", gateway=gateway
    )
    entities, relations = build_entity_rows("doc-1", entity_records, relation_records)

    assert {e.name for e in entities} == {"Ada Lovelace", "Acme Corp", "Babbage Inc"}
    assert len(entities) == 3  # "ada lovelace"/"person" deduped against the first mention
    assert all(e.document_id == "doc-1" for e in entities)

    assert len(relations) == 2
    ada_id = next(e.id for e in entities if e.name == "Ada Lovelace")
    acme_id = next(e.id for e in entities if e.name == "Acme Corp")
    babbage_id = next(e.id for e in entities if e.name == "Babbage Inc")
    relation_pairs = {(r.source_entity_id, r.target_entity_id, r.relation) for r in relations}
    assert relation_pairs == {
        (ada_id, acme_id, "works at"),
        (ada_id, babbage_id, "founded"),
    }


async def test_extract_entities_is_best_effort_on_a_chunk_failure():
    ok_output = _EntityExtractionOutput(
        entities=[_ExtractedEntity(name="Ada Lovelace", type="PERSON", description=None)],
        relations=[],
    )
    gateway = ScriptedGateway([RuntimeError("provider down"), ok_output])
    chunks = [_chunk(0, "broken chunk"), _chunk(1, "Ada Lovelace, a mathematician.")]

    entity_records, relation_records = await extract_entities(
        chunks, document_title="Bio", gateway=gateway
    )

    assert relation_records == []
    assert [e.name for e in entity_records] == ["Ada Lovelace"]
