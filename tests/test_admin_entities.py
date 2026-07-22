"""`/admin/entities/{id}` (description correction) and `/admin/entity-aliases`
(naming correction, ADR — knowledge-graph maintenance): an admin edits an
entity's description directly, or records that two spellings ("Postgres"/
"PostgreSQL") are the same real-world entity — the latter renames every
already-persisted matching `Entity` row across every document and re-embeds
it, so `PostgresEntityStore._alias_entity_ids`'s exact-match cross-document
bridge connects them from the next query on."""

from storages.postgres.models import Document, Entity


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
    assert body["alias"]["canonical_name"] == "PostgreSQL"

    async with db_session_factory() as session:
        renamed = await session.get(Entity, "e-a")
        untouched_b = await session.get(Entity, "e-b")
        untouched_c = await session.get(Entity, "e-c")

    assert renamed.name == "PostgreSQL"
    assert renamed.embedding == [0.1, 0.2, 0.3]
    assert untouched_b.name == "PostgreSQL"  # already canonical, not touched
    assert untouched_c.name == "Postgres"  # different type, not touched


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
