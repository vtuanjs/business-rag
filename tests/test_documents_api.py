"""`DELETE /documents/{document_id}` — admin-only deletion that must remove
every DB row derived from a document (chunks, figures, knowledge-graph
entities/relations, ingestion jobs, ACLs — deleted explicitly by
`DocumentStore.delete`) and clean up its `ObjectStore` blobs (figure crops +
the original upload)."""

from storages.postgres.models import (
    Chunk,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
    Entity,
    EntityRelation,
    Figure,
    IngestionJob,
    UploadedFile,
)


async def _seed_document_with_children(db_session_factory, fake_object_store):
    """Inserts one `Document` with one row in every child table (plus its
    source `UploadedFile` ownership row), and a figure blob + the original
    upload blob in the fake object store. Returns the document id."""
    async with db_session_factory() as session:
        document = Document(source_uri="/files/doc-key", title="Refund policy")
        session.add(document)
        await session.commit()
        await session.refresh(document)

        chunk = Chunk(document_id=document.id, ordinal=0, text="chunk text")
        figure = Figure(document_id=document.id, object_key="figure-key")
        entity_a = Entity(document_id=document.id, name="Acme", type="ORG")
        entity_b = Entity(document_id=document.id, name="Widget", type="PRODUCT")
        uploaded_file = UploadedFile(
            user_id=1, object_key="doc-key", content_type="application/pdf", size_bytes=14
        )
        session.add_all([chunk, figure, entity_a, entity_b, uploaded_file])
        await session.commit()
        await session.refresh(entity_a)
        await session.refresh(entity_b)

        relation = EntityRelation(
            document_id=document.id,
            source_entity_id=entity_a.id,
            target_entity_id=entity_b.id,
            relation="makes",
        )
        job = IngestionJob(document_id=document.id, state="DONE")
        acl = DocumentAcl(
            document_id=document.id,
            principal_type=DocumentAclPrincipalType.USER,
            principal_id="1",
        )
        session.add_all([relation, job, acl])
        await session.commit()

    await fake_object_store.put("doc-key", b"original bytes", content_type="application/pdf")
    await fake_object_store.put("figure-key", b"png bytes", content_type="image/png")
    return document.id


async def test_delete_document_cascades_children_and_blobs(
    client, admin_headers, db_session_factory, fake_object_store
):
    document_id = await _seed_document_with_children(db_session_factory, fake_object_store)

    response = await client.delete(f"/documents/{document_id}", headers=admin_headers)
    assert response.status_code == 204

    async with db_session_factory() as session:
        assert await session.get(Document, document_id) is None

    from sqlmodel import select

    async with db_session_factory() as session:
        for model in (Chunk, Figure, Entity, EntityRelation, IngestionJob, DocumentAcl):
            rows = (await session.exec(select(model).where(model.document_id == document_id))).all()
            assert rows == [], f"{model.__name__} rows survived document deletion"

    async with db_session_factory() as session:
        assert (
            await session.exec(select(UploadedFile).where(UploadedFile.object_key == "doc-key"))
        ).first() is None

    assert "doc-key" not in fake_object_store._blobs
    assert "figure-key" not in fake_object_store._blobs


async def test_delete_document_requires_admin(
    client, auth_headers, db_session_factory, fake_object_store
):
    document_id = await _seed_document_with_children(db_session_factory, fake_object_store)

    response = await client.delete(f"/documents/{document_id}", headers=auth_headers)
    assert response.status_code == 403

    async with db_session_factory() as session:
        assert await session.get(Document, document_id) is not None


async def test_delete_document_404_for_unknown_id(client, admin_headers):
    response = await client.delete("/documents/does-not-exist", headers=admin_headers)
    assert response.status_code == 404


async def test_rename_document(client, admin_headers, db_session_factory, fake_object_store):
    document_id = await _seed_document_with_children(db_session_factory, fake_object_store)

    response = await client.patch(
        f"/documents/{document_id}", json={"title": "Updated title"}, headers=admin_headers
    )
    assert response.status_code == 204

    async with db_session_factory() as session:
        document = await session.get(Document, document_id)
        assert document.title == "Updated title"


async def test_rename_document_requires_admin(
    client, auth_headers, db_session_factory, fake_object_store
):
    document_id = await _seed_document_with_children(db_session_factory, fake_object_store)

    response = await client.patch(
        f"/documents/{document_id}", json={"title": "Updated title"}, headers=auth_headers
    )
    assert response.status_code == 403


async def test_rename_document_404_for_unknown_id(client, admin_headers):
    response = await client.patch(
        "/documents/does-not-exist", json={"title": "New title"}, headers=admin_headers
    )
    assert response.status_code == 404
