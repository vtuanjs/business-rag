"""`DELETE /documents/{document_id}` — admin-only deletion that must remove
every DB row derived from a document (chunks, figures, knowledge-graph
entities/relations, ingestion jobs, ACLs — deleted explicitly by
`DocumentStore.delete`) and clean up its `ObjectStore` blobs (figure crops +
the original upload)."""

from sqlmodel import select

from storages.postgres.models import (
    Chunk,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
    DocumentFile,
    DocumentStatus,
    Entity,
    EntityRelation,
    Figure,
    IngestionJob,
    UploadedFile,
)


async def test_queue_ingestion_dispatches_one_task_per_file(
    client, auth_headers, stub_ingest_dispatch
):
    """`POST /documents` must hand each file to the worker (ADR 0020) rather
    than running it in this process — with the job id it already wrote, so the
    task works off the row the caller is handed to poll."""
    response = await client.post(
        "/documents",
        json={"source_uris": ["/files/a-key", "/files/b-key"]},
        headers=auth_headers,
    )
    assert response.status_code == 202

    assert [d.source_uri for d in stub_ingest_dispatch] == ["/files/a-key", "/files/b-key"]
    assert all(d.job_id for d in stub_ingest_dispatch)
    # Only the last file of a batch carries a supersede, so the replaced file
    # is retired once — after the whole batch is in.
    assert [d.supersedes for d in stub_ingest_dispatch] == [None, None]


async def test_add_files_rejects_an_unknown_supersedes_id(
    client, admin_headers, db_session_factory
):
    async with db_session_factory() as session:
        document = Document(id="doc-super", title="Doc", status=DocumentStatus.READY)
        session.add(document)
        await session.commit()

    response = await client.post(
        "/documents/doc-super/files",
        json={"source_uris": ["/files/new-key"], "supersedes": "nope"},
        headers=admin_headers,
    )
    assert response.status_code == 404


async def _seed_document_with_children(db_session_factory, fake_object_store):
    """Inserts one `Document` container with one `DocumentFile` and one row in
    every child table (plus its source `UploadedFile` ownership row), and a
    figure blob + the original upload blob in the fake object store. Returns
    the document id."""
    async with db_session_factory() as session:
        document = Document(title="Refund policy", status=DocumentStatus.READY)
        session.add(document)
        await session.commit()
        await session.refresh(document)

        document_file = DocumentFile(
            document_id=document.id,
            source_uri="/files/doc-key",
            filename="doc.pdf",
            status=DocumentStatus.READY,
        )
        session.add(document_file)
        await session.commit()
        await session.refresh(document_file)

        chunk = Chunk(
            document_id=document.id,
            document_file_id=document_file.id,
            ordinal=0,
            text="chunk text",
        )
        figure = Figure(
            document_id=document.id, document_file_id=document_file.id, object_key="figure-key"
        )
        entity_a = Entity(
            document_id=document.id, document_file_id=document_file.id, name="Acme", type="ORG"
        )
        entity_b = Entity(
            document_id=document.id,
            document_file_id=document_file.id,
            name="Widget",
            type="PRODUCT",
        )
        uploaded_file = UploadedFile(
            user_id=1, object_key="doc-key", content_type="application/pdf", size_bytes=14
        )
        session.add_all([chunk, figure, entity_a, entity_b, uploaded_file])
        await session.commit()
        await session.refresh(entity_a)
        await session.refresh(entity_b)

        relation = EntityRelation(
            document_id=document.id,
            document_file_id=document_file.id,
            source_entity_id=entity_a.id,
            target_entity_id=entity_b.id,
            relation="makes",
        )
        job = IngestionJob(document_id=document.id, document_file_id=document_file.id, state="DONE")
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

    async with db_session_factory() as session:
        for model in (
            Chunk,
            Figure,
            Entity,
            EntityRelation,
            IngestionJob,
            DocumentAcl,
            DocumentFile,
        ):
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


async def _seed_document_with_two_files(db_session_factory, fake_object_store):
    """One container with two files, each with its own chunk/figure/blob +
    `UploadedFile` row. Returns (document_id, file_a_id, file_b_id)."""
    async with db_session_factory() as session:
        document = Document(title="Handbook", status=DocumentStatus.READY)
        session.add(document)
        await session.commit()
        await session.refresh(document)

        files = []
        for label in ("a", "b"):
            document_file = DocumentFile(
                document_id=document.id,
                source_uri=f"/files/{label}-key",
                filename=f"{label}.pdf",
                status=DocumentStatus.READY,
            )
            session.add(document_file)
            await session.commit()
            await session.refresh(document_file)
            # Every child table keyed on `document_file_id`, so delete covers
            # them all — including the entity->relation and file->child FK
            # ordering `delete_with_children` has to get right on Postgres.
            entity = Entity(
                document_id=document.id,
                document_file_id=document_file.id,
                name=f"{label}-entity",
                type="ORG",
            )
            session.add(entity)
            await session.commit()
            await session.refresh(entity)
            session.add_all(
                [
                    Chunk(
                        document_id=document.id,
                        document_file_id=document_file.id,
                        ordinal=0,
                        text=f"{label} chunk",
                    ),
                    Figure(
                        document_id=document.id,
                        document_file_id=document_file.id,
                        object_key=f"{label}-figure",
                    ),
                    IngestionJob(
                        document_id=document.id,
                        document_file_id=document_file.id,
                        state="DONE",
                    ),
                    EntityRelation(
                        document_id=document.id,
                        document_file_id=document_file.id,
                        source_entity_id=entity.id,
                        target_entity_id=entity.id,
                        relation="self",
                    ),
                    UploadedFile(
                        user_id=1,
                        object_key=f"{label}-key",
                        content_type="application/pdf",
                        size_bytes=9,
                    ),
                ]
            )
            await session.commit()
            files.append(document_file.id)
    for label in ("a", "b"):
        await fake_object_store.put(f"{label}-key", b"bytes", content_type="application/pdf")
        await fake_object_store.put(f"{label}-figure", b"png", content_type="image/png")
    return document.id, files[0], files[1]


async def test_list_document_files(client, auth_headers, db_session_factory, fake_object_store):
    document_id, file_a, file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.get(f"/documents/{document_id}/files", headers=auth_headers)
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["items"]}
    assert ids == {file_a, file_b}


async def test_list_document_files_404_for_unknown_document(client, auth_headers):
    response = await client.get("/documents/nope/files", headers=auth_headers)
    assert response.status_code == 404


async def test_delete_document_file_removes_only_that_file(
    client, admin_headers, db_session_factory, fake_object_store
):
    document_id, file_a, file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )

    response = await client.delete(
        f"/documents/{document_id}/files/{file_a}", headers=admin_headers
    )
    assert response.status_code == 204

    async with db_session_factory() as session:
        # File A and its children are gone; the container and file B survive.
        assert await session.get(DocumentFile, file_a) is None
        assert await session.get(DocumentFile, file_b) is not None
        assert await session.get(Document, document_id) is not None
        a_chunks = (await session.exec(select(Chunk).where(Chunk.document_file_id == file_a))).all()
        b_chunks = (await session.exec(select(Chunk).where(Chunk.document_file_id == file_b))).all()
        assert a_chunks == []
        assert len(b_chunks) == 1
        # Every other child table keyed on the file is gone too, and only for
        # file A — the FK-dependency-ordered bulk delete on Postgres.
        for model in (Figure, IngestionJob, Entity, EntityRelation):
            a_rows = (
                await session.exec(select(model).where(model.document_file_id == file_a))
            ).all()
            b_rows = (
                await session.exec(select(model).where(model.document_file_id == file_b))
            ).all()
            assert a_rows == []
            assert len(b_rows) == 1

    assert "a-key" not in fake_object_store._blobs
    assert "a-figure" not in fake_object_store._blobs
    assert "b-key" in fake_object_store._blobs


async def test_delete_document_file_404_for_file_on_other_document(
    client, admin_headers, db_session_factory, fake_object_store
):
    document_id, file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.delete(f"/documents/other-doc/files/{file_a}", headers=admin_headers)
    assert response.status_code == 404


async def test_delete_document_file_requires_admin(
    client, auth_headers, db_session_factory, fake_object_store
):
    document_id, file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.delete(f"/documents/{document_id}/files/{file_a}", headers=auth_headers)
    assert response.status_code == 403


async def test_rename_document_file_sets_title(
    client, admin_headers, db_session_factory, fake_object_store
):
    document_id, file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )

    response = await client.patch(
        f"/documents/{document_id}/files/{file_a}",
        json={"title": "Onboarding Guide"},
        headers=admin_headers,
    )
    assert response.status_code == 204

    async with db_session_factory() as session:
        renamed = await session.get(DocumentFile, file_a)
        assert renamed is not None
        assert renamed.title == "Onboarding Guide"


async def test_rename_document_file_404_for_file_on_other_document(
    client, admin_headers, db_session_factory, fake_object_store
):
    _document_id, file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.patch(
        f"/documents/other-doc/files/{file_a}",
        json={"title": "X"},
        headers=admin_headers,
    )
    assert response.status_code == 404


async def test_rename_document_file_requires_admin(
    client, auth_headers, db_session_factory, fake_object_store
):
    document_id, file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.patch(
        f"/documents/{document_id}/files/{file_a}",
        json={"title": "X"},
        headers=auth_headers,
    )
    assert response.status_code == 403


async def test_add_document_files_registers_rows(
    client, admin_headers, db_session_factory, fake_object_store, monkeypatch
):
    document_id, _file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )

    # The real pipeline never runs here: `stub_ingest_dispatch` (autouse)
    # captures the dispatch instead of enqueueing it. This asserts the
    # rows/jobs get created and queued.
    response = await client.post(
        f"/documents/{document_id}/files",
        json={"source_uris": ["/files/c-key"]},
        headers=admin_headers,
    )
    assert response.status_code == 202
    source_uris = {item["source_uri"] for item in response.json()["items"]}
    assert "/files/c-key" in source_uris

    async with db_session_factory() as session:
        added = (
            await session.exec(
                select(DocumentFile).where(DocumentFile.source_uri == "/files/c-key")
            )
        ).first()
        assert added is not None
        assert added.document_id == document_id


async def test_add_document_files_404_for_unknown_document(client, admin_headers):
    response = await client.post(
        "/documents/nope/files", json={"source_uris": ["/files/x"]}, headers=admin_headers
    )
    assert response.status_code == 404


async def test_add_document_files_requires_admin(
    client, auth_headers, db_session_factory, fake_object_store
):
    document_id, _file_a, _file_b = await _seed_document_with_two_files(
        db_session_factory, fake_object_store
    )
    response = await client.post(
        f"/documents/{document_id}/files",
        json={"source_uris": ["/files/c-key"]},
        headers=auth_headers,
    )
    assert response.status_code == 403
