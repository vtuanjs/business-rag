"""`/admin/entities/{id}` (description correction) and `/admin/entity-aliases`
(naming correction, ADR — knowledge-graph maintenance): an admin edits an
entity's description directly, or records that two spellings ("Postgres"/
"PostgreSQL") are the same real-world entity — the latter renames every
already-persisted matching `Entity` row across every document and re-embeds
it, so `PostgresEntityStore._alias_entity_ids`'s exact-match cross-document
bridge connects them from the next query on."""

import pytest
from sqlmodel import select

from modules.entity_merge import EntityMergeOutput
from storages.postgres.models import Chunk, ChunkEntity, Document, Entity, EntityRelation


async def _seed_document(db_session_factory, *, doc_id: str) -> str:
    async with db_session_factory() as session:
        document = Document(id=doc_id, source_uri=f"/files/{doc_id}", title=doc_id)
        session.add(document)
        await session.commit()
        await session.refresh(document)
        return document.id


async def _seed_entity(
    db_session_factory, *, entity_id: str, document_id: str, name: str, type_: str = "PRODUCT"
) -> str:
    async with db_session_factory() as session:
        entity = Entity(id=entity_id, document_id=document_id, name=name, type=type_)
        session.add(entity)
        await session.commit()
        await session.refresh(entity)
        return entity.id


async def _fake_embed_text(text, **kwargs):
    return [0.1, 0.2, 0.3]


async def test_admin_can_update_entity_description(client, admin_headers, db_session_factory):
    doc_id = await _seed_document(db_session_factory, doc_id="doc-1")
    entity_id = await _seed_entity(
        db_session_factory, entity_id="e-1", document_id=doc_id, name="Ada"
    )

    response = await client.patch(
        f"/admin/entities/{entity_id}",
        json={"description": "A mathematician"},
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json()["description"] == "A mathematician"


async def test_update_entity_description_404s_for_unknown_entity(client, admin_headers):
    response = await client.patch(
        "/admin/entities/does-not-exist", json={"description": "x"}, headers=admin_headers
    )
    assert response.status_code == 404


async def test_entity_endpoints_require_admin(client, auth_headers, db_session_factory):
    doc_id = await _seed_document(db_session_factory, doc_id="doc-1")
    entity_id = await _seed_entity(
        db_session_factory, entity_id="e-1", document_id=doc_id, name="Ada"
    )

    response = await client.patch(
        f"/admin/entities/{entity_id}", json={"description": "x"}, headers=auth_headers
    )
    assert response.status_code == 403

    response = await client.get("/admin/entity-aliases", headers=auth_headers)
    assert response.status_code == 403


async def test_admin_can_create_alias_and_it_renames_and_reembeds_matching_entities(
    client, admin_headers, db_session_factory, monkeypatch
):
    monkeypatch.setattr("ingestion.entities.embed_text", _fake_embed_text)

    doc_a = await _seed_document(db_session_factory, doc_id="doc-a")
    doc_b = await _seed_document(db_session_factory, doc_id="doc-b")
    await _seed_entity(db_session_factory, entity_id="e-a", document_id=doc_a, name="Postgres")
    await _seed_entity(db_session_factory, entity_id="e-b", document_id=doc_b, name="PostgreSQL")
    # A different type is untouched even though the name matches.
    await _seed_entity(
        db_session_factory, entity_id="e-c", document_id=doc_a, name="Postgres", type_="TOOL"
    )

    response = await client.post(
        "/admin/entity-aliases",
        json={
            "alias_name": "Postgres",
            "alias_type": "PRODUCT",
            "canonical_name": "PostgreSQL",
            "canonical_type": "PRODUCT",
        },
        headers=admin_headers,
    )

    assert response.status_code == 201
    body = response.json()
    assert body["entities_renamed"] == 1
    assert body["entities_merged"] == 0  # doc_a and doc_b are different documents
    assert body["alias"]["canonical_name"] == "PostgreSQL"

    async with db_session_factory() as session:
        renamed = await session.get(Entity, "e-a")
        untouched_b = await session.get(Entity, "e-b")
        untouched_c = await session.get(Entity, "e-c")

    assert renamed.name == "PostgreSQL"
    assert renamed.embedding == [0.1, 0.2, 0.3]
    assert untouched_b.name == "PostgreSQL"  # already canonical, not touched
    assert untouched_c.name == "Postgres"  # different type, not touched


async def test_merging_within_the_same_document_hides_the_duplicate_node(
    client, admin_headers, db_session_factory, monkeypatch
):
    """The bug report this guards: renaming alone leaves two rows with the
    same name in one document's graph — the duplicate must actually
    disappear, not just get relabeled."""
    monkeypatch.setattr("ingestion.entities.embed_text", _fake_embed_text)

    doc_a = await _seed_document(db_session_factory, doc_id="doc-a")
    await _seed_entity(db_session_factory, entity_id="e-old", document_id=doc_a, name="PostgreSQL")
    await _seed_entity(db_session_factory, entity_id="e-new", document_id=doc_a, name="Postgres")

    async with db_session_factory() as session:
        chunk = Chunk(id="chunk-1", document_id=doc_a, ordinal=0, text="uses postgres")
        session.add(chunk)
        session.add(ChunkEntity(chunk_id="chunk-1", entity_id="e-new", document_id=doc_a))
        session.add(ChunkEntity(chunk_id="chunk-1", entity_id="e-old", document_id=doc_a))
        session.add(
            EntityRelation(
                document_id=doc_a,
                source_entity_id="e-new",
                target_entity_id="e-old",
                relation="self",
            )
        )
        await session.commit()

    response = await client.post(
        "/admin/entity-aliases",
        json={
            "alias_name": "Postgres",
            "alias_type": "PRODUCT",
            "canonical_name": "PostgreSQL",
            "canonical_type": "PRODUCT",
        },
        headers=admin_headers,
    )

    assert response.status_code == 201
    body = response.json()
    assert body["entities_merged"] == 1

    graph_response = await client.get(f"/documents/{doc_a}/knowledge-graph", headers=admin_headers)
    nodes = graph_response.json()["nodes"]
    assert len(nodes) == 1  # the duplicate is gone, not just renamed
    assert nodes[0]["id"] == "e-old"  # oldest row survives as canonical

    async with db_session_factory() as session:
        links = (
            await session.exec(select(ChunkEntity).where(ChunkEntity.chunk_id == "chunk-1"))
        ).all()
        # Both links pointed at the same chunk — the duplicate link was
        # dropped rather than doubling up on the survivor.
        assert len(links) == 1
        assert links[0].entity_id == "e-old"


async def test_merging_within_the_same_document_combines_both_descriptions(
    client, admin_headers, db_session_factory, monkeypatch
):
    """The bug report this guards: a duplicate's description used to be
    silently discarded whenever the survivor already had one — it must be
    combined instead, not dropped."""
    monkeypatch.setattr("ingestion.entities.embed_text", _fake_embed_text)

    async def _fake_run(self, data):
        return EntityMergeOutput(
            description=f"combined: {data.description_a} | {data.description_b}"
        )

    monkeypatch.setattr("api.admin.EntityMergeModule.run", _fake_run)

    doc_a = await _seed_document(db_session_factory, doc_id="doc-a")
    await _seed_entity(db_session_factory, entity_id="e-old", document_id=doc_a, name="PostgreSQL")
    await _seed_entity(db_session_factory, entity_id="e-new", document_id=doc_a, name="Postgres")
    async with db_session_factory() as session:
        old = await session.get(Entity, "e-old")
        old.description = "A relational database."
        new = await session.get(Entity, "e-new")
        new.description = "Also supports JSON documents."
        session.add_all([old, new])
        await session.commit()

    response = await client.post(
        "/admin/entity-aliases",
        json={
            "alias_name": "Postgres",
            "alias_type": "PRODUCT",
            "canonical_name": "PostgreSQL",
            "canonical_type": "PRODUCT",
        },
        headers=admin_headers,
    )

    assert response.status_code == 201
    assert response.json()["entities_merged"] == 1

    async with db_session_factory() as session:
        survivor = await session.get(Entity, "e-old")
    assert survivor.description == (
        "combined: A relational database. | Also supports JSON documents."
    )


async def test_merging_keeps_survivor_description_if_combine_call_fails(
    client, admin_headers, db_session_factory, monkeypatch
):
    monkeypatch.setattr("ingestion.entities.embed_text", _fake_embed_text)

    async def _failing_run(self, data):
        raise RuntimeError("all providers failed")

    monkeypatch.setattr("api.admin.EntityMergeModule.run", _failing_run)

    doc_a = await _seed_document(db_session_factory, doc_id="doc-a")
    await _seed_entity(db_session_factory, entity_id="e-old", document_id=doc_a, name="PostgreSQL")
    await _seed_entity(db_session_factory, entity_id="e-new", document_id=doc_a, name="Postgres")
    async with db_session_factory() as session:
        old = await session.get(Entity, "e-old")
        old.description = "A relational database."
        new = await session.get(Entity, "e-new")
        new.description = "Also supports JSON documents."
        session.add_all([old, new])
        await session.commit()

    response = await client.post(
        "/admin/entity-aliases",
        json={
            "alias_name": "Postgres",
            "alias_type": "PRODUCT",
            "canonical_name": "PostgreSQL",
            "canonical_type": "PRODUCT",
        },
        headers=admin_headers,
    )

    assert response.status_code == 201
    async with db_session_factory() as session:
        survivor = await session.get(Entity, "e-old")
    assert survivor.description == "A relational database."  # best-effort: kept, not blanked


async def test_admin_can_list_and_delete_entity_alias(client, admin_headers, db_session_factory):
    create_response = await client.post(
        "/admin/entity-aliases",
        json={
            "alias_name": "pg",
            "alias_type": "PRODUCT",
            "canonical_name": "PostgreSQL",
            "canonical_type": "PRODUCT",
        },
        headers=admin_headers,
    )
    alias_id = create_response.json()["alias"]["id"]

    list_response = await client.get("/admin/entity-aliases", headers=admin_headers)
    assert [row["id"] for row in list_response.json()["items"]] == [alias_id]

    delete_response = await client.delete(
        f"/admin/entity-aliases/{alias_id}", headers=admin_headers
    )
    assert delete_response.status_code == 204

    list_after = await client.get("/admin/entity-aliases", headers=admin_headers)
    assert list_after.json()["items"] == []


async def test_delete_entity_alias_404s_for_unknown_id(client, admin_headers):
    response = await client.delete("/admin/entity-aliases/does-not-exist", headers=admin_headers)
    assert response.status_code == 404


async def test_search_entities_requires_a_query(client, admin_headers):
    # `q` is validated (`Query(min_length=1)`) before the handler runs, so
    # this never reaches `EntityStore.search_entities` — safe to assert
    # against the test suite's sqlite session, which can't run `to_tsquery`.
    response = await client.get("/admin/entities/search", headers=admin_headers)
    assert response.status_code == 422


async def test_search_entities_requires_admin(client, auth_headers):
    response = await client.get("/admin/entities/search?q=postgres", headers=auth_headers)
    assert response.status_code == 403


async def test_search_entities_raises_not_implemented_on_sqlite(db_session_factory):
    """Full-text `entities.tsv @@ to_tsquery(...)` is Postgres-only — same
    guard shape as `PostgresChunkStore.sparse_search` — so this documents the
    failure mode rather than silently degrading to a slower/different scan
    on a backend that doesn't have the generated column at all."""
    from storages.postgres.store import PostgresEntityStore

    async with db_session_factory() as session:
        store = PostgresEntityStore(session)
        with pytest.raises(NotImplementedError):
            await store.search_entities("postgres")
