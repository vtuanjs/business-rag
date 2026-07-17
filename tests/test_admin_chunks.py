"""API tests for `GET /admin/documents/{id}/chunks` (`api.admin`) — the
read-only chunk inspector: what the chunker actually produced, the
`context_header` the enrich pass wrote, and whether each chunk embedded.

Read-only is the design, not an omission (ADR 0019) — there is deliberately
no write counterpart to assert on here."""

from storages.postgres.models import Chunk, Document, DocumentFile, DocumentStatus


async def _seed(session_factory, *, document_id="doc-c"):
    async with session_factory() as session:
        session.add(Document(id=document_id, title="Doc", status=DocumentStatus.READY))
        session.add_all(
            [
                DocumentFile(id="file-a", document_id=document_id, source_uri="/files/a"),
                DocumentFile(id="file-b", document_id=document_id, source_uri="/files/b"),
            ]
        )
        await session.commit()
        session.add_all(
            [
                Chunk(
                    document_id=document_id,
                    document_file_id="file-a",
                    ordinal=1,
                    text="second",
                    context_header="As of 2024-03-01. Header.",
                    embedding=[0.1] * 8,
                ),
                Chunk(
                    document_id=document_id,
                    document_file_id="file-a",
                    ordinal=0,
                    text="first",
                    embedding=None,
                ),
                Chunk(
                    document_id=document_id,
                    document_file_id="file-b",
                    ordinal=0,
                    text="other file",
                    embedding=[0.1] * 8,
                ),
            ]
        )
        await session.commit()


async def test_lists_chunks_in_file_and_ordinal_order(client, admin_headers, db_session_factory):
    await _seed(db_session_factory)
    response = await client.get("/admin/documents/doc-c/chunks", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert [c["text"] for c in body["items"]] == ["first", "second", "other file"]


async def test_exposes_the_header_split_and_embedding_presence(
    client, admin_headers, db_session_factory
):
    """The header/text split is the point of inspecting: the header is what
    gets embedded, `text` alone is what the model sees. A missing embedding
    is the other thing worth spotting."""
    await _seed(db_session_factory)
    response = await client.get("/admin/documents/doc-c/chunks", headers=admin_headers)
    items = {c["text"]: c for c in response.json()["items"]}
    assert items["second"]["context_header"] == "As of 2024-03-01. Header."
    assert items["second"]["embedding_present"] is True
    assert items["first"]["context_header"] is None
    assert items["first"]["embedding_present"] is False
    # The raw vector is never serialized — unreadable, and it would dwarf the
    # response.
    assert "embedding" not in items["second"]


async def test_filters_by_file_and_pages(client, admin_headers, db_session_factory):
    await _seed(db_session_factory)
    response = await client.get(
        "/admin/documents/doc-c/chunks?document_file_id=file-a", headers=admin_headers
    )
    body = response.json()
    assert body["total"] == 2
    assert [c["text"] for c in body["items"]] == ["first", "second"]

    response = await client.get(
        "/admin/documents/doc-c/chunks?limit=1&offset=1", headers=admin_headers
    )
    body = response.json()
    assert body["total"] == 3  # total is the unpaged count
    assert [c["text"] for c in body["items"]] == ["second"]


async def test_unknown_document_404s(client, admin_headers):
    response = await client.get("/admin/documents/nope/chunks", headers=admin_headers)
    assert response.status_code == 404


async def test_requires_admin(client, auth_headers, db_session_factory):
    await _seed(db_session_factory)
    response = await client.get("/admin/documents/doc-c/chunks", headers=auth_headers)
    assert response.status_code == 403
