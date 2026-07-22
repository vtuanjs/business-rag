"""`ingestion.entities.extract_entities`/`build_entity_rows`/
`link_chunk_entities`/`embed_entities`: one extraction call per chunk,
best-effort (a failing chunk contributes nothing but never raises), entities
deduped by `(name, type)` within a document, relations resolved against that
dedup map, and each entity linked back to the chunks it came from + embedded
for graph retrieval (ADR 0017)."""

from ingestion.chunk import ChunkRecord
from ingestion.entities import (
    EntityRecord,
    RelationRecord,
    _ExtractedEntity,
    _ExtractedRelation,
    _EntityExtractionOutput,
    apply_admin_aliases,
    build_entity_rows,
    embed_entities,
    extract_entities,
    link_chunk_entities,
)
from settings import RagSettings
from storages.postgres.models import Entity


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
    graph = build_entity_rows("doc-1", entity_records, relation_records)
    entities, relations = graph.entities, graph.relations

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

    # Ada appears in both chunks (ordinals 0 and 1); Acme only in chunk 0,
    # Babbage only in chunk 1 — the deduped entity unions its chunk ordinals.
    assert graph.chunk_ordinals_by_entity_id[ada_id] == {0, 1}
    assert graph.chunk_ordinals_by_entity_id[acme_id] == {0}
    assert graph.chunk_ordinals_by_entity_id[babbage_id] == {1}


async def test_extract_entities_merges_near_duplicate_names_across_chunks():
    # Same real-world entity extracted under three different spellings across
    # chunks, since each chunk is extracted in isolation with no shared
    # naming context — this must collapse to one entity, not three.
    chunk_one = _EntityExtractionOutput(
        entities=[_ExtractedEntity(name="Postgres", type="PRODUCT", description=None)],
        relations=[],
    )
    chunk_two = _EntityExtractionOutput(
        entities=[_ExtractedEntity(name="PostgreSQL", type="PRODUCT", description="A database")],
        relations=[],
    )
    chunk_three = _EntityExtractionOutput(
        entities=[_ExtractedEntity(name="PostgreSQL", type="PRODUCT", description=None)],
        relations=[],
    )
    gateway = ScriptedGateway([chunk_one, chunk_two, chunk_three])
    chunks = [
        _chunk(0, "Uses Postgres for storage."),
        _chunk(1, "PostgreSQL is a database."),
        _chunk(2, "Backed by PostgreSQL."),
    ]

    entity_records, relation_records = await extract_entities(
        chunks, document_title="Stack", gateway=gateway
    )

    assert relation_records == []
    assert len(entity_records) == 1
    merged = entity_records[0]
    # "PostgreSQL" mentioned twice vs "Postgres" once — most-frequent spelling wins.
    assert merged.name == "PostgreSQL"
    assert merged.description == "A database"
    assert merged.chunk_ordinals == {0, 1, 2}


async def test_extract_entities_keeps_dissimilar_same_type_entities_apart():
    chunk = _EntityExtractionOutput(
        entities=[
            _ExtractedEntity(name="America", type="LOCATION", description=None),
            _ExtractedEntity(name="Bank of America", type="LOCATION", description=None),
        ],
        relations=[],
    )
    gateway = ScriptedGateway([chunk])
    entity_records, _ = await extract_entities(
        [_chunk(0, "America and Bank of America.")], document_title="Doc", gateway=gateway
    )
    assert {e.name for e in entity_records} == {"America", "Bank of America"}


def test_apply_admin_aliases_renames_and_merges_via_admin_correction():
    # "pg" wasn't algorithmically fuzzy-merged with "PostgreSQL" (too short a
    # name for the similarity heuristic to trust), but an admin has recorded
    # both as aliases of the same canonical entity.
    pg = EntityRecord(name="pg", type="PRODUCT", chunk_ordinals={0})
    postgresql = EntityRecord(
        name="PostgreSQL", type="PRODUCT", description="A database", chunk_ordinals={1}
    )
    unrelated = EntityRecord(name="Redis", type="PRODUCT", chunk_ordinals={2})
    relation = RelationRecord(
        source="pg",
        source_type="PRODUCT",
        target="Redis",
        target_type="PRODUCT",
        relation="alternative to",
    )

    alias_map = {("pg", "product"): ("PostgreSQL", "PRODUCT")}
    merged, relations = apply_admin_aliases([pg, postgresql, unrelated], [relation], alias_map)

    assert {r.name for r in merged} == {"PostgreSQL", "Redis"}
    canonical = next(r for r in merged if r.name == "PostgreSQL")
    assert canonical.chunk_ordinals == {0, 1}
    assert canonical.description == "A database"
    assert relations[0].source == "PostgreSQL"


def test_apply_admin_aliases_is_a_noop_with_no_matching_alias():
    record = EntityRecord(name="Ada Lovelace", type="PERSON", chunk_ordinals={0})
    merged, relations = apply_admin_aliases([record], [], {})
    assert merged == [record]
    assert relations == []


async def test_link_chunk_entities_maps_ordinals_to_chunk_ids():
    chunk_output = _EntityExtractionOutput(
        entities=[
            _ExtractedEntity(name="Ada Lovelace", type="PERSON", description=None),
            _ExtractedEntity(name="Acme Corp", type="ORGANIZATION", description=None),
        ],
        relations=[],
    )
    gateway = ScriptedGateway([chunk_output])
    entity_records, relation_records = await extract_entities(
        [_chunk(0, "Ada Lovelace works at Acme Corp.")], document_title="Bio", gateway=gateway
    )
    graph = build_entity_rows("doc-1", entity_records, relation_records)

    links = link_chunk_entities(
        graph, {0: "chunk-abc"}, document_id="doc-1", document_file_id="file-1"
    )
    assert {(link.chunk_id, link.entity_id) for link in links} == {
        ("chunk-abc", entity.id) for entity in graph.entities
    }
    assert all(link.document_file_id == "file-1" for link in links)
    # An ordinal with no surviving chunk contributes no link.
    assert link_chunk_entities(graph, {}, document_id="doc-1", document_file_id="file-1") == []


async def test_embed_entities_is_best_effort_on_embed_failure(monkeypatch):
    import ingestion.entities as entities_module

    async def _boom(*args, **kwargs):
        raise RuntimeError("embedding model down")

    monkeypatch.setattr(entities_module, "embed_text", _boom)
    entities = [Entity(document_id="doc-1", name="Ada", type="PERSON")]
    await embed_entities(entities, settings=RagSettings(_env_file=None))
    # A failed embed leaves the entity unsearchable, never raising.
    assert entities[0].embedding is None


async def test_embed_entities_stores_the_returned_vector(monkeypatch):
    import ingestion.entities as entities_module

    async def _fake_embed(text, **kwargs):
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(entities_module, "embed_text", _fake_embed)
    entities = [Entity(document_id="doc-1", name="Ada", type="PERSON", description="Mathematician")]
    await embed_entities(entities, settings=RagSettings(_env_file=None))
    assert entities[0].embedding == [0.1, 0.2, 0.3]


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
