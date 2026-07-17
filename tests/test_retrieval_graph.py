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


async def _seed_two_documents(session) -> None:
    """Doc A: "Alice" (seed, embedded near the query) → "Payments". Doc B: a
    second "Alice" row (same name/type, no embedding — reachable only by the
    cross-document bridge, never as a seed) → "Atlas". The Atlas chunk lives in
    doc B and is only reachable via Alice_A ≡ Alice_B → Atlas."""
    for doc_id in ("doc-a", "doc-b"):
        session.add(Document(id=doc_id, title=doc_id))
    session.add(Chunk(id="c-a-alice", document_id="doc-a", ordinal=0, text="Alice leads Payments"))
    session.add(Chunk(id="c-b-atlas", document_id="doc-b", ordinal=0, text="Alice owns Atlas"))
    session.add(
        Entity(id="alice-a", document_id="doc-a", name="Alice", type="PERSON", embedding=[1.0, 0.0])
    )
    session.add(Entity(id="pay-a", document_id="doc-a", name="Payments", type="ORG"))
    # Same real-world entity in doc B — distinct row, no embedding (bridge-only).
    session.add(Entity(id="alice-b", document_id="doc-b", name="Alice", type="PERSON"))
    session.add(Entity(id="atlas-b", document_id="doc-b", name="Atlas", type="PROJECT"))
    session.add(
        EntityRelation(
            document_id="doc-a",
            source_entity_id="alice-a",
            target_entity_id="pay-a",
            relation="leads",
        )
    )
    session.add(
        EntityRelation(
            document_id="doc-b",
            source_entity_id="alice-b",
            target_entity_id="atlas-b",
            relation="owns",
        )
    )
    session.add(ChunkEntity(entity_id="alice-a", chunk_id="c-a-alice", document_id="doc-a"))
    session.add(ChunkEntity(entity_id="atlas-b", chunk_id="c-b-atlas", document_id="doc-b"))
    await session.commit()


async def test_graph_search_bridges_across_documents(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_two_documents(session)
        store = PostgresEntityStore(session)
        # Query matches Alice in doc A; the answer chunk (Atlas) is in doc B,
        # reachable only as Alice_A ≡ Alice_B → Atlas_B.
        results = await store.graph_search(
            embedding=[1.0, 0.0], entity_limit=1, hops=1, cross_document=True
        )
    assert "c-b-atlas" in {chunk.id for chunk, _ in results}


async def test_graph_search_stays_within_document_when_cross_document_off(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_two_documents(session)
        store = PostgresEntityStore(session)
        results = await store.graph_search(
            embedding=[1.0, 0.0], entity_limit=1, hops=1, cross_document=False
        )
    chunk_ids = {chunk.id for chunk, _ in results}
    assert "c-a-alice" in chunk_ids
    assert "c-b-atlas" not in chunk_ids  # the doc-B island is unreachable


async def test_graph_search_cross_document_still_respects_acl(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_two_documents(session)
        # Only doc-a is granted to the caller; doc-b is not.
        session.add(
            DocumentAcl(
                document_id="doc-a",
                principal_type=DocumentAclPrincipalType.USER,
                principal_id="7",
            )
        )
        await session.commit()
        store = PostgresEntityStore(session)
        results = await store.graph_search(
            embedding=[1.0, 0.0],
            entity_limit=1,
            hops=1,
            cross_document=True,
            principal_ids=[(DocumentAclPrincipalType.USER, "7")],
        )
    chunk_ids = {chunk.id for chunk, _ in results}
    # The bridge reaches Atlas_B, but its chunk is in an inaccessible document
    # — ACL must block it. Only the accessible doc-A chunk survives.
    assert chunk_ids == {"c-a-alice"}


async def _seed_fuzzy_documents(session) -> None:
    """Doc A: "Alice Smith" (seed) → Payments. Doc B: "A. Smith" — the same
    person under a different spelling (near-identical embedding, so *fuzzy*
    matches but exact (name,type) does not) → Atlas."""
    for doc_id in ("doc-a", "doc-b"):
        session.add(Document(id=doc_id, title=doc_id))
    session.add(Chunk(id="c-a", document_id="doc-a", ordinal=0, text="Alice Smith leads Payments"))
    session.add(Chunk(id="c-b", document_id="doc-b", ordinal=0, text="A. Smith owns Atlas"))
    session.add(
        Entity(
            id="alice-a",
            document_id="doc-a",
            name="Alice Smith",
            type="PERSON",
            embedding=[1.0, 0.0],
        )
    )
    session.add(Entity(id="pay-a", document_id="doc-a", name="Payments", type="ORG"))
    session.add(
        Entity(
            id="asmith-b",
            document_id="doc-b",
            name="A. Smith",
            type="PERSON",
            embedding=[0.99, 0.14],
        )
    )
    session.add(Entity(id="atlas-b", document_id="doc-b", name="Atlas", type="PROJECT"))
    session.add(
        EntityRelation(
            document_id="doc-b",
            source_entity_id="asmith-b",
            target_entity_id="atlas-b",
            relation="owns",
        )
    )
    session.add(ChunkEntity(entity_id="alice-a", chunk_id="c-a", document_id="doc-a"))
    session.add(ChunkEntity(entity_id="atlas-b", chunk_id="c-b", document_id="doc-b"))
    await session.commit()


async def test_graph_search_fuzzy_bridges_spelling_variants(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        await _seed_fuzzy_documents(session)
        store = PostgresEntityStore(session)
        # Exact bridge alone can't connect "Alice Smith" and "A. Smith" → doc B
        # unreachable.
        exact_only = await store.graph_search(
            embedding=[1.0, 0.0], entity_limit=1, hops=1, cross_document=True, fuzzy=False
        )
        # Fuzzy bridge connects them by embedding similarity → doc B chunk in.
        fuzzy = await store.graph_search(
            embedding=[1.0, 0.0],
            entity_limit=1,
            hops=1,
            cross_document=True,
            fuzzy=True,
            fuzzy_threshold=0.85,
        )
    assert "c-b" not in {chunk.id for chunk, _ in exact_only}
    assert "c-b" in {chunk.id for chunk, _ in fuzzy}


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
