"""`ingestion.tasks` — the Hatchet task that runs one file's parse/chunk/embed
pipeline on the worker (ADR 0020), plus the startup sweep that re-queues a
file orphaned by engine loss.

These drive `_ingest_file` directly with stubbed stores rather than going
through the task decorator: the suite has no engine, and the behavior worth
pinning (temp-file hydration, when a supersede is applied) is the function's,
not the decorator's."""

from contextlib import asynccontextmanager


from ingestion import tasks as tasks_module
from ingestion.tasks import IngestFileInput
from storages.postgres.models import DocumentFile, IngestionJob, IngestionJobState


class _FakeJobStore:
    def __init__(self):
        self.finished: list[tuple] = []

    async def get(self, job_id):
        return IngestionJob(id=job_id, document_id="doc", document_file_id="file")

    async def finish(self, job_id, *, state, error=None):
        self.finished.append((job_id, state, error))
        return None


class _FakeFileStore:
    def __init__(self, *, document_file=None):
        self._document_file = document_file
        self.marked: list[tuple] = []

    async def get(self, file_id):
        if self._document_file is not None:
            return self._document_file
        return DocumentFile(id=file_id, document_id="doc", source_uri="/files/k.md")

    async def mark_superseded(self, file_id, *, superseded_by_id):
        self.marked.append((file_id, superseded_by_id))
        return None


class _Stores:
    def __init__(self, *, file_store, job_store):
        self.document_store = object()
        self.document_file_store = file_store
        self.chunk_store = object()
        self.figure_store = object()
        self.entity_store = object()
        self.ingestion_job_store = job_store
        self.chunk_artifact_store = object()


def _install(monkeypatch, *, stores, object_bytes=b"# body", get_raises=False):
    class _FakeObjectStore:
        async def get(self, key):
            if get_raises:
                raise RuntimeError("blob gone")
            return object_bytes, "text/markdown"

    async def _get_object_store():
        return _FakeObjectStore()

    @asynccontextmanager
    async def _get_ingestion_stores():
        yield stores

    monkeypatch.setattr(tasks_module, "get_object_store", _get_object_store)
    monkeypatch.setattr(tasks_module, "get_ingestion_stores", _get_ingestion_stores)


async def test_ingest_task_passes_a_hydrated_local_parse_path(monkeypatch):
    """Regression: the task must hand `run_tracked_sync` a real local
    `parse_path` (the temp file it hydrated the uploaded blob into) — not the
    `/files/<key>` reference, which Docling can't open (the source of an early
    "No such file or directory" ingestion failure)."""
    captured: dict = {}
    stores = _Stores(file_store=_FakeFileStore(), job_store=_FakeJobStore())
    _install(monkeypatch, stores=stores, object_bytes=b"# hello world")

    async def _fake_run_tracked_sync(**kwargs):
        captured.update(kwargs)
        with open(kwargs["parse_path"], "rb") as handle:
            captured["contents"] = handle.read()
        return IngestionJob(id="job", document_id="doc", state=IngestionJobState.DONE)

    monkeypatch.setattr(tasks_module, "run_tracked_sync", _fake_run_tracked_sync)

    await tasks_module._ingest_file(
        IngestFileInput(
            document_id="doc", document_file_id="file", source_uri="/files/k.md", job_id="job"
        )
    )

    assert not captured["parse_path"].startswith("/files/")
    assert captured["contents"] == b"# hello world"


async def _run_with_outcome(monkeypatch, *, job_state, supersedes):
    """Drives `_ingest_file` with `run_tracked_sync` stubbed to a given
    outcome, returning the `mark_superseded` calls it made."""
    file_store = _FakeFileStore()
    stores = _Stores(file_store=file_store, job_store=_FakeJobStore())
    _install(monkeypatch, stores=stores)

    async def _fake_run_tracked_sync(**kwargs):
        return IngestionJob(id="job", document_id="doc", document_file_id="new", state=job_state)

    async def _noop_recompute(*args, **kwargs):
        return None

    monkeypatch.setattr(tasks_module, "run_tracked_sync", _fake_run_tracked_sync)
    monkeypatch.setattr(tasks_module, "recompute_document_status", _noop_recompute)

    await tasks_module._ingest_file(
        IngestFileInput(
            document_id="doc",
            document_file_id="new",
            source_uri="/files/k.md",
            job_id="job",
            supersedes=supersedes,
        )
    )
    return file_store.marked


async def test_supersession_is_applied_only_after_a_successful_ingest(monkeypatch):
    marked = await _run_with_outcome(
        monkeypatch, job_state=IngestionJobState.DONE, supersedes="old"
    )
    assert marked == [("old", "new")]


async def test_failed_ingest_leaves_the_old_file_live(monkeypatch):
    """A superseded file is excluded from retrieval immediately, so marking it
    on a failed ingest would drop the document from the knowledge base with no
    replacement in place — the stale answer is the lesser evil."""
    marked = await _run_with_outcome(
        monkeypatch, job_state=IngestionJobState.FAILED, supersedes="old"
    )
    assert marked == []


async def test_missing_blob_fails_the_job_rather_than_hanging(monkeypatch):
    """Nothing to ingest without the bytes — the job must land FAILED, not sit
    RUNNING forever waiting on a task that already gave up."""
    job_store = _FakeJobStore()
    stores = _Stores(file_store=_FakeFileStore(), job_store=job_store)
    _install(monkeypatch, stores=stores, get_raises=True)

    await tasks_module._ingest_file(
        IngestFileInput(
            document_id="doc", document_file_id="file", source_uri="/files/k.md", job_id="job"
        )
    )

    assert job_store.finished == [
        ("job", IngestionJobState.FAILED, "failed to fetch uploaded object")
    ]


async def test_file_deleted_between_queue_and_run_fails_the_job(monkeypatch):
    job_store = _FakeJobStore()

    class _GoneFileStore(_FakeFileStore):
        async def get(self, file_id):
            return None

    stores = _Stores(file_store=_GoneFileStore(), job_store=job_store)
    _install(monkeypatch, stores=stores)

    await tasks_module._ingest_file(
        IngestFileInput(
            document_id="doc", document_file_id="file", source_uri="/files/k.md", job_id="job"
        )
    )

    assert job_store.finished == [
        ("job", IngestionJobState.FAILED, "document file no longer exists")
    ]


class _ReconcileJobStore(_FakeJobStore):
    def __init__(self, stale):
        super().__init__()
        self._stale = stale

    async def list_stale_running(self, *, started_before, limit):
        return self._stale


async def test_reconcile_requeues_an_orphaned_job(monkeypatch):
    """The gap Hatchet's own worker-loss reassignment can't cover: the engine
    itself didn't survive, so the job sits RUNNING with no task behind it."""
    job_store = _ReconcileJobStore(
        [IngestionJob(id="stale", document_id="doc", document_file_id="file")]
    )
    stores = _Stores(file_store=_FakeFileStore(), job_store=job_store)
    _install(monkeypatch, stores=stores)

    dispatched: list = []

    async def _dispatch(input, **kwargs):
        dispatched.append(input)

    monkeypatch.setattr(tasks_module.ingest_file_task, "aio_run_no_wait", _dispatch)

    await tasks_module.reconcile_stale_ingestion_jobs()

    assert [d.job_id for d in dispatched] == ["stale"]
    assert dispatched[0].source_uri == "/files/k.md"


async def test_reconcile_fails_out_a_job_whose_file_is_gone(monkeypatch):
    """Nothing left to ingest, so re-queueing would only orphan it again."""
    job_store = _ReconcileJobStore(
        [IngestionJob(id="stale", document_id="doc", document_file_id="file")]
    )

    class _GoneFileStore(_FakeFileStore):
        async def get(self, file_id):
            return None

    stores = _Stores(file_store=_GoneFileStore(), job_store=job_store)
    _install(monkeypatch, stores=stores)

    dispatched: list = []

    async def _dispatch(input, **kwargs):
        dispatched.append(input)

    monkeypatch.setattr(tasks_module.ingest_file_task, "aio_run_no_wait", _dispatch)

    await tasks_module.reconcile_stale_ingestion_jobs()

    assert dispatched == []
    assert job_store.finished == [
        ("stale", IngestionJobState.FAILED, "document file no longer exists")
    ]
