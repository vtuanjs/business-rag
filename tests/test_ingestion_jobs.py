"""`ingestion.jobs.run_tracked_sync` durability: a failure raised anywhere in
`sync_document` must leave both the `IngestionJob` row and the `Document`
row in a visibly failed state (never a silent success at the job layer
paired with a document stranded at PENDING/PROCESSING forever)."""

from ingestion.jobs import run_tracked_sync
from storages.postgres.models import Document, DocumentStatus, IngestionJob, IngestionJobState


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
