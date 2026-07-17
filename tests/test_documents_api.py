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
    IngestionJobState,
    UploadedFile,
)

from api import documents as documents_module


async def test_ingest_file_in_background_passes_hydrated_parse_path(monkeypatch):
    """Regression: `_ingest_file_in_background` must hand `run_tracked_sync` a
    real local `parse_path` (the temp file it hydrated the uploaded blob into)
    — not the `/files/<key>` reference, which Docling can't open (the source
    of an early "No such file or directory" ingestion failure)."""
    captured: dict = {}

    class _FakeObjectStore:
        async def get(self, key):
            return b"# hello world", "text/markdown"

    async def _fake_get_object_store():
        return _FakeObjectStore()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    def _fake_session_factory():
        return lambda: _FakeSession()

    class _FakeFileStore:
        def __init__(self, _session):
            pass

        async def get(self, file_id):
            return DocumentFile(id=file_id, document_id="doc", source_uri="/files/k.md")

    async def _fake_run_tracked_sync(**kwargs):
        captured.update(kwargs)
        with open(kwargs["parse_path"], "rb") as handle:
            captured["contents"] = handle.read()
        return None

    monkeypatch.setattr(documents_module, "get_object_store", _fake_get_object_store)
    monkeypatch.setattr(documents_module, "new_session_factory", _fake_session_factory)
    monkeypatch.setattr(documents_module, "PostgresDocumentStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresDocumentFileStore", _FakeFileStore)
    monkeypatch.setattr(documents_module, "PostgresChunkStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresFigureStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresEntityStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresIngestionJobStore", lambda s: object())
    monkeypatch.setattr(documents_module, "run_tracked_sync", _fake_run_tracked_sync)

    job = IngestionJob(id="job", document_id="doc", document_file_id="file")
    await documents_module._ingest_file_in_background(
        document_id="doc", document_file_id="file", source_uri="/files/k.md", job=job
    )

    assert captured["parse_path"] is not None
    assert not captured["parse_path"].startswith("/files/")
    assert captured["contents"] == b"# hello world"


async def _run_background_ingest(monkeypatch, *, job_state, supersedes):
    """Drives `_ingest_file_in_background` with `run_tracked_sync` stubbed to
    a given outcome, returning the `mark_superseded` calls it made."""
    marked: list[tuple] = []

    class _FakeObjectStore:
        async def get(self, key):
            return b"# body", "text/markdown"

    async def _fake_get_object_store():
        return _FakeObjectStore()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _FakeFileStore:
        def __init__(self, _session):
            pass

        async def get(self, file_id):
            return DocumentFile(id=file_id, document_id="doc", source_uri="/files/k.md")

        async def mark_superseded(self, file_id, *, superseded_by_id):
            marked.append((file_id, superseded_by_id))
            return None

    async def _fake_run_tracked_sync(**kwargs):
        return IngestionJob(id="job", document_id="doc", document_file_id="new", state=job_state)

    async def _noop_recompute(*args, **kwargs):
        return None

    monkeypatch.setattr(documents_module, "get_object_store", _fake_get_object_store)
    monkeypatch.setattr(documents_module, "new_session_factory", lambda: lambda: _FakeSession())
    monkeypatch.setattr(documents_module, "PostgresDocumentStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresDocumentFileStore", _FakeFileStore)
    monkeypatch.setattr(documents_module, "PostgresChunkStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresFigureStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresEntityStore", lambda s: object())
    monkeypatch.setattr(documents_module, "PostgresIngestionJobStore", lambda s: object())
    monkeypatch.setattr(documents_module, "run_tracked_sync", _fake_run_tracked_sync)
    monkeypatch.setattr(documents_module, "recompute_document_status", _noop_recompute)

    job = IngestionJob(id="job", document_id="doc", document_file_id="new")
    await documents_module._ingest_file_in_background(
        document_id="doc",
        document_file_id="new",
        source_uri="/files/k.md",
        job=job,
        supersedes=supersedes,
    )
    return marked


async def test_supersession_is_applied_only_after_a_successful_ingest(monkeypatch):
    marked = await _run_background_ingest(
        monkeypatch, job_state=IngestionJobState.DONE, supersedes="old"
    )
    assert marked == [("old", "new")]


async def test_failed_ingest_leaves_the_old_file_live(monkeypatch):
    """A superseded file is excluded from retrieval immediately, so marking it
    on a failed ingest would drop the document from the knowledge base with no
    replacement in place — the stale answer is the lesser evil."""
    marked = await _run_background_ingest(
        monkeypatch, job_state=IngestionJobState.FAILED, supersedes="old"
    )
    assert marked == []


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

    async def _noop(**kwargs):
        return None

    # Don't run the real Docling pipeline in the background — just assert the
    # rows/jobs get created and queued.
    monkeypatch.setattr("api.documents._ingest_file_in_background", _noop)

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
