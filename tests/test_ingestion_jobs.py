"""`ingestion.jobs.run_tracked_sync` durability: a failure raised anywhere in
`sync_document` must leave both the `IngestionJob` row and the `Document`
row in a visibly failed state (never a silent success at the job layer
paired with a document stranded at PENDING/PROCESSING forever). Also covers
`run_tracked_sync` opening an OTel `INGESTION` session and stamping its id
onto the job row when tracing is enabled (ADR 0008)."""

from contextlib import asynccontextmanager

import opentelemetry.trace as otel_trace_api
import pytest
from opentelemetry.util._once import Once

from ingestion.jobs import run_tracked_sync
from observability import otel
from storages.postgres.models import (
    Document,
    DocumentStatus,
    IngestionJob,
    IngestionJobState,
    TraceSessionKind,
)
from storages.postgres.store import (
    PostgresIngestionJobStore,
    PostgresSessionStore,
    PostgresTraceStore,
)


def _reset_global_tracer_provider() -> None:
    otel_trace_api._TRACER_PROVIDER = None
    otel_trace_api._TRACER_PROVIDER_SET_ONCE = Once()


@pytest.fixture(autouse=True)
def _reset_otel_state():
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None
    _reset_global_tracer_provider()
    yield
    otel._provider = None
    otel._trace_store_factory = None
    otel._session_store_factory = None
    _reset_global_tracer_provider()


@pytest.fixture
def sqlite_trace_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresTraceStore(session)

    return _factory


@pytest.fixture
def sqlite_session_store_factory(sqlite_session_factory):
    @asynccontextmanager
    async def _factory():
        async with sqlite_session_factory() as session:
            yield PostgresSessionStore(session)

    return _factory


class _FakeDocumentStore:
    def __init__(self, document: Document) -> None:
        self._document = document
        self.status_calls: list[str] = []

    async def set_status(self, document_id, *, status, page_count=None):
        assert document_id == self._document.id
        self._document.status = status
        self.status_calls.append(status)
        return self._document


class _FakeIngestionJobStore:
    def __init__(self, job: IngestionJob) -> None:
        self._job = job

    async def finish(self, job_id, *, state, error=None):
        assert job_id == self._job.id
        self._job.state = state
        self._job.error = error
        return self._job

    async def set_trace_session_id(self, job_id, trace_session_id):
        assert job_id == self._job.id
        self._job.trace_session_id = trace_session_id


async def test_run_tracked_sync_marks_document_failed_on_non_embedding_error(monkeypatch):
    """A parse/chunk/enrich failure (anything other than `EmbeddingFailure`,
    which `sync_document` already handles itself) used to leave `Document.
    status` stuck at PENDING/PROCESSING even though the job was FAILED."""
    document = Document(id="doc-1", source_uri="/files/broken.md", status=DocumentStatus.PENDING)
    job = IngestionJob(id="job-1", document_id="doc-1", state=IngestionJobState.RUNNING)
    document_store = _FakeDocumentStore(document)
    ingestion_job_store = _FakeIngestionJobStore(job)

    async def _raise_sync_document(**kwargs):
        raise ValueError("File format not allowed")

    monkeypatch.setattr("ingestion.jobs.sync_document", _raise_sync_document)

    finished_job = await run_tracked_sync(
        document=document,
        document_store=document_store,
        chunk_store=None,
        figure_store=None,
        entity_store=None,
        object_store=None,
        ingestion_job_store=ingestion_job_store,
        job=job,
    )

    assert finished_job.state == IngestionJobState.FAILED
    assert document.status == DocumentStatus.FAILED
    assert document_store.status_calls == [DocumentStatus.FAILED]


async def test_run_tracked_sync_leaves_ready_document_alone_on_later_error(monkeypatch):
    """If `sync_document` somehow raises after already marking the document
    READY, don't stomp that back to FAILED."""
    document = Document(id="doc-2", source_uri="/files/ok.md", status=DocumentStatus.READY)
    job = IngestionJob(id="job-2", document_id="doc-2", state=IngestionJobState.RUNNING)
    document_store = _FakeDocumentStore(document)
    ingestion_job_store = _FakeIngestionJobStore(job)

    async def _raise_sync_document(**kwargs):
        raise ValueError("boom after READY")

    monkeypatch.setattr("ingestion.jobs.sync_document", _raise_sync_document)

    finished_job = await run_tracked_sync(
        document=document,
        document_store=document_store,
        chunk_store=None,
        figure_store=None,
        entity_store=None,
        object_store=None,
        ingestion_job_store=ingestion_job_store,
        job=job,
    )

    assert finished_job.state == IngestionJobState.FAILED
    assert document.status == DocumentStatus.READY
    assert document_store.status_calls == []


async def test_run_tracked_sync_stamps_trace_session_id_when_tracing_enabled(
    monkeypatch, sqlite_session_factory, sqlite_trace_store_factory, sqlite_session_store_factory
):
    """`run_tracked_sync` opens an OTel `INGESTION` session around the
    `sync_document` call and persists its id onto the job row, so
    `GET /admin/documents/{id}/ingestion-trace` can resolve a run to its
    trace."""
    monkeypatch.setenv(otel._ENV_FLAG, "1")
    otel.configure(
        trace_store_factory=sqlite_trace_store_factory,
        session_store_factory=sqlite_session_store_factory,
    )

    async def _fake_sync_document(**kwargs):
        return None

    monkeypatch.setattr("ingestion.jobs.sync_document", _fake_sync_document)

    async with sqlite_session_factory() as session:
        job_store = PostgresIngestionJobStore(session)
        job = await job_store.create(
            IngestionJob(id="job-3", document_id="doc-3", state=IngestionJobState.RUNNING)
        )
        document = Document(id="doc-3", source_uri="/files/ok.md", status=DocumentStatus.PENDING)

        finished_job = await run_tracked_sync(
            document=document,
            document_store=None,
            chunk_store=None,
            figure_store=None,
            entity_store=None,
            object_store=None,
            ingestion_job_store=job_store,
            job=job,
        )

    assert finished_job.state == IngestionJobState.DONE
    assert finished_job.trace_session_id is not None

    async with sqlite_session_store_factory() as store:
        session_row = await store.get(finished_job.trace_session_id)
    assert session_row is not None
    assert session_row.kind == TraceSessionKind.INGESTION


async def test_run_tracked_sync_leaves_trace_session_id_none_when_tracing_disabled(monkeypatch):
    monkeypatch.delenv(otel._ENV_FLAG, raising=False)
    document = Document(id="doc-4", source_uri="/files/ok.md", status=DocumentStatus.PENDING)
    job = IngestionJob(id="job-4", document_id="doc-4", state=IngestionJobState.RUNNING)
    ingestion_job_store = _FakeIngestionJobStore(job)

    async def _fake_sync_document(**kwargs):
        return None

    monkeypatch.setattr("ingestion.jobs.sync_document", _fake_sync_document)

    finished_job = await run_tracked_sync(
        document=document,
        document_store=None,
        chunk_store=None,
        figure_store=None,
        entity_store=None,
        object_store=None,
        ingestion_job_store=ingestion_job_store,
        job=job,
    )

    assert finished_job.state == IngestionJobState.DONE
    assert finished_job.trace_session_id is None
