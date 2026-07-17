"""`PostgresEntityStore.graph_search` — the knowledge-graph retrieval channel
(ADR 0017): match nearest entities by embedding, expand one hop over
relations, resolve to their source chunks via `chunk_entities`, ACL-scoped by
the owning document. Exercised over the SQLite in-python fallback path (no
pgvector), the same offline stand-in the dense-search tests rely on."""

import pytest

from storages.postgres.models import (
    Chunk,
    ChunkEntity,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
    Entity,
    EntityRelation,
)
from storages.postgres.store import PostgresEntityStore


async def _seed_graph(session, *, with_acl: bool = False) -> None:
    """One document, three chunks, three entities. Ada (chunk 0) is embedded
    near the query vector; Acme (chunk 1) is a graph neighbour of Ada; Zebra
    (chunk 2) is unrelated and far from the query."""
    document = Document(id="doc-1", title="Bio")
    session.add(document)
    if with_acl:
        session.add(
            DocumentAcl(
                document_id="doc-1",
                principal_type=DocumentAclPrincipalType.USER,
                principal_id="7",
            )
        )
    for ordinal, cid in ((0, "chunk-ada"), (1, "chunk-acme"), (2, "chunk-zebra")):
        session.add(Chunk(id=cid, document_id="doc-1", ordinal=ordinal, text=f"text {ordinal}"))
    entities = [
        Entity(id="e-ada", document_id="doc-1", name="Ada", type="PERSON", embedding=[1.0, 0.0]),
        Entity(id="e-acme", document_id="doc-1", name="Acme", type="ORG", embedding=[0.0, 1.0]),
        Entity(id="e-zebra", document_id="doc-1", name="Zebra", type="ORG", embedding=[-1.0, 0.0]),
    ]
    for entity in entities:
        session.add(entity)
    session.add(
        EntityRelation(
            document_id="doc-1",
            source_entity_id="e-ada",
            target_entity_id="e-acme",
            relation="works at",
        )
    )
    for eid, cid in (("e-ada", "chunk-ada"), ("e-acme", "chunk-acme"), ("e-zebra", "chunk-zebra")):
        session.add(ChunkEntity(entity_id=eid, chunk_id=cid, document_id="doc-1"))
    await session.commit()


async def test_graph_search_returns_seed_and_one_hop_neighbour_chunks(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_graph(session)
        store = PostgresEntityStore(session)
        # Query vector aligned with Ada; one hop reaches Acme; Zebra is neither
        # a close match nor a neighbour, so its chunk must not appear.
        results = await store.graph_search(embedding=[1.0, 0.0], entity_limit=1, hops=1)

    chunk_ids = {chunk.id for chunk, _score in results}
    assert chunk_ids == {"chunk-ada", "chunk-acme"}
    # The directly-matched seed chunk outranks the hop-expanded neighbour.
    assert results[0][0].id == "chunk-ada"


async def test_graph_search_zero_hops_returns_only_seed_chunk(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_graph(session)
        store = PostgresEntityStore(session)
        results = await store.graph_search(embedding=[1.0, 0.0], entity_limit=1, hops=0)

    assert {chunk.id for chunk, _ in results} == {"chunk-ada"}


async def test_graph_search_none_embedding_returns_empty(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_graph(session)
        store = PostgresEntityStore(session)
        assert await store.graph_search(embedding=None) == []


async def test_graph_search_scopes_by_acl(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_graph(session, with_acl=True)
        store = PostgresEntityStore(session)
        # A principal that matches the document's ACL sees results...
        allowed = await store.graph_search(
            embedding=[1.0, 0.0],
            entity_limit=3,
            hops=1,
            principal_ids=[(DocumentAclPrincipalType.USER, "7")],
        )
        # ...one that matches nothing is failed closed (empty), even though
        # the entities exist.
        denied = await store.graph_search(
            embedding=[1.0, 0.0],
            entity_limit=3,
            hops=1,
            principal_ids=[(DocumentAclPrincipalType.USER, "999")],
        )

    assert {chunk.id for chunk, _ in allowed}
    assert denied == []


@pytest.mark.parametrize("hops", [1, 2])
async def test_graph_search_replace_round_trips_chunk_entities(sqlite_session_factory, hops):
    """`replace_for_document_file` persists entities + relations +
    chunk_entities in FK-safe order, and re-running it replaces cleanly."""
    async with sqlite_session_factory() as session:
        document = Document(id="doc-1", title="Bio")
        session.add(document)
        session.add(Chunk(id="c0", document_id="doc-1", document_file_id="f1", ordinal=0, text="t"))
        await session.commit()

        store = PostgresEntityStore(session)
        entity = Entity(
            id="e1",
            document_id="doc-1",
            document_file_id="f1",
            name="Ada",
            type="PERSON",
            embedding=[1.0, 0.0],
        )
        link = ChunkEntity(
            entity_id="e1", chunk_id="c0", document_id="doc-1", document_file_id="f1"
        )
        await store.replace_for_document_file("f1", [entity], [], [link])

        results = await store.graph_search(embedding=[1.0, 0.0], entity_limit=1, hops=hops)
        assert {chunk.id for chunk, _ in results} == {"c0"}

        # Re-running the replace wipes the prior graph and writes the new one.
        await store.replace_for_document_file("f1", [], [], [])
        assert await store.graph_search(embedding=[1.0, 0.0], entity_limit=1, hops=hops) == []
