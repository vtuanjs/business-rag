"""API tests for `GET /admin/documents/{id}/ingestion-trace` (`api.admin`):
resolving a document's latest ingestion run to its OTel trace, covering the
never-ingested / not-traced / traced cases (mirrors `test_admin_traces.py`'s
session-detail coverage, ADR 0008)."""

from datetime import timedelta

from pkg.utils import naive_utcnow
from storages.postgres.models import Document, DocumentStatus, IngestionJob, IngestionJobState
from tests.factories import make_trace_session, make_trace_span


async def _seed_document(session_factory, document_id: str) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id, source_uri=f"/files/{document_id}.md", status=DocumentStatus.READY
            )
        )
        await session.commit()


async def _seed_job(session_factory, *, document_id: str, **overrides) -> str:
    async with session_factory() as session:
        fields = {
            "id": f"job-{document_id}",
            "document_id": document_id,
            "state": IngestionJobState.DONE,
        }
        fields.update(overrides)
        row = IngestionJob(**fields)
        session.add(row)
        await session.commit()
        return row.id


async def test_ingestion_trace_requires_admin(client, auth_headers):
    response = await client.get("/admin/documents/doc-1/ingestion-trace", headers=auth_headers)
    assert response.status_code == 403


async def test_ingestion_trace_empty_when_never_ingested(client, admin_headers):
    response = await client.get("/admin/documents/doc-1/ingestion-trace", headers=admin_headers)
    assert response.status_code == 200
    assert response.json() == {"job": None, "session": None}


async def test_ingestion_trace_job_without_session(client, admin_headers, db_session_factory):
    await _seed_document(db_session_factory, "doc-2")
    await _seed_job(db_session_factory, document_id="doc-2")

    response = await client.get("/admin/documents/doc-2/ingestion-trace", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["session"] is None
    assert body["job"]["id"] == "job-doc-2"
    assert body["job"]["state"] == "DONE"


async def test_ingestion_trace_returns_session_with_spans(
    client, admin_headers, db_session_factory
):
    await _seed_document(db_session_factory, "doc-3")
    async with db_session_factory() as session:
        trace_session = make_trace_session(kind="INGESTION")
        session.add(trace_session)
        await session.commit()
        session_id = trace_session.id
    await _seed_job(db_session_factory, document_id="doc-3", trace_session_id=session_id)
    async with db_session_factory() as session:
        session.add(make_trace_span(session_id=session_id, name="ingestion.sync_document"))
        await session.commit()

    response = await client.get("/admin/documents/doc-3/ingestion-trace", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["job"]["id"] == "job-doc-3"
    assert body["session"]["id"] == session_id
    assert body["session"]["kind"] == "INGESTION"
    assert len(body["session"]["spans"]) == 1
    assert body["session"]["spans"][0]["name"] == "ingestion.sync_document"


async def test_ingestion_trace_uses_latest_job_when_reingested(
    client, admin_headers, db_session_factory
):
    """A re-ingested document has multiple `IngestionJob` rows — the
    endpoint must resolve to the most recent run, not the first."""
    await _seed_document(db_session_factory, "doc-4")
    now = naive_utcnow()
    async with db_session_factory() as session:
        session.add(
            IngestionJob(
                id="job-doc-4-old",
                document_id="doc-4",
                state=IngestionJobState.DONE,
                started_at=now - timedelta(minutes=10),
            )
        )
        await session.commit()
    async with db_session_factory() as session:
        session.add(
            IngestionJob(
                id="job-doc-4-new",
                document_id="doc-4",
                state=IngestionJobState.DONE,
                started_at=now,
            )
        )
        await session.commit()

    response = await client.get("/admin/documents/doc-4/ingestion-trace", headers=admin_headers)
    assert response.status_code == 200
    assert response.json()["job"]["id"] == "job-doc-4-new"
