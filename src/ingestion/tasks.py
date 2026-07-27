"""Durable execution of document ingestion (`POST /documents`,
`POST /documents/{id}/files`, `PUT .../valid-from` — all in `api.documents`).

**One Hatchet task per file**, matching the pipeline's own unit of work: a
`DocumentFile` is what `ingestion.sync.sync_document_file` parses, chunks and
embeds, and what `replace_for_document_file` scopes its writes to. A crash
therefore costs one file, never a whole multi-file upload — and the engine
reassigns the file in flight rather than stranding it.

Why this moved off FastAPI `BackgroundTasks` (ADR 0020's reasoning, applied to
ingestion): a background task runs *inside the API process*, so a deploy or
restart mid-parse killed the run with no record beyond an `IngestionJob` left
stuck `RUNNING`, and there was nothing to look at while it ran. As a task it
gets a Hatchet run id, a dashboard row, and — because `open_session` adopts the
Hatchet `workflow_run_id` when it runs inside a task — `IngestionJob.trace_session_id`
becomes *the same id* that resolves in the Hatchet dashboard, in Jaeger, and in
`trace_sessions`. One id traces a bad ingest end to end, instead of a detached
`uuid7()` with no run behind it.

Ingestion is CPU/IO-heavy but not rate-limited by a provider, and an upload is
something a user is waiting on, so — like `evals.tasks` — it carries no rate
limit and no concurrency key. `retries=0` for the same reason the eval task
does: `run_tracked_sync` already records its own failure on the job row rather
than raising, so a retry would only re-run a pass that deliberately swallowed
its error, re-spending the enrich/expand/caption/entity model calls doing it.
"""

import logging
import tempfile
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel

from ingestion.jobs import run_tracked_sync
from ingestion.sync import recompute_document_status
from orchestrator import Context, hatchet
from pkg.utils import naive_utcnow, object_key_from_file_path
from storages.postgres.models import IngestionJobState
from storages.providers import get_ingestion_stores, get_object_store

logger = logging.getLogger(__name__)

# An IngestionJob still RUNNING this long after it started is treated as
# orphaned (its worker *and* the engine died) rather than merely slow.
# Generous: a large PDF pays a Docling parse plus one LLM call per chunk for
# enrich/expand/entities, so a legitimately slow file must never be swept.
INGESTION_JOB_STALE_AFTER = timedelta(hours=2)

# Caps one file's pipeline. Must exceed the stale cutoff's intent rather than
# match it: the engine kills the run at this bound, which is what lets the
# sweep below treat anything older as genuinely orphaned.
_EXECUTION_TIMEOUT = INGESTION_JOB_STALE_AFTER

# How long a queued file may wait for a free worker slot — a bulk upload
# legitimately queues behind itself, same reasoning as `evals.tasks`.
_SCHEDULE_TIMEOUT = timedelta(hours=1)

# Page size for the startup sweep's scan — bounded rather than unpaged, same
# reasoning as `evals.tasks._STALE_SCAN_LIMIT`.
_STALE_SCAN_LIMIT = 200


class IngestFileInput(BaseModel):
    """One file's ingestion payload. `job_id` rather than a serialized job:
    the row was already written synchronously by the request handler (so the
    caller could be handed a pollable id in the same response), and re-reading
    it here keeps the task working off current state rather than a snapshot
    taken before it queued."""

    document_id: str
    document_file_id: str
    source_uri: str
    job_id: str
    # An existing file id on the same document, marked replaced only *after*
    # this file ingests successfully — see `_ingest_file`.
    supersedes: str | None = None


async def _ingest_file(input: IngestFileInput) -> None:
    """Hydrates the uploaded object's bytes into a temp file for Docling
    (`source_uri` is a `/files/<key>` path, not a filesystem path) and runs the
    pipeline for one file.

    `supersedes` (pre-validated by the caller) is marked replaced only once
    this file is DONE, never up front: a superseded file drops out of retrieval
    immediately, so marking it early would open a window where neither it nor
    its replacement is retrievable — and a failed ingest would leave the
    knowledge base permanently short a document."""
    object_store = await get_object_store()
    # The route validated this path's shape before queueing, so an unwrap
    # failure here means the stored `source_uri` itself is malformed.
    key = object_key_from_file_path(input.source_uri) or input.source_uri
    try:
        data, _content_type = await object_store.get(key)
    except Exception:  # noqa: BLE001 — nothing to ingest without the bytes
        logger.exception("ingest task: failed to fetch %s", input.source_uri)
        async with get_ingestion_stores() as stores:
            await stores.ingestion_job_store.finish(
                input.job_id,
                state=IngestionJobState.FAILED,
                error="failed to fetch uploaded object",
            )
        return

    with tempfile.NamedTemporaryFile(suffix=Path(key).suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        async with get_ingestion_stores() as stores:
            document_file = await stores.document_file_store.get(input.document_file_id)
            if document_file is None:  # deleted between queueing and running
                await stores.ingestion_job_store.finish(
                    input.job_id,
                    state=IngestionJobState.FAILED,
                    error="document file no longer exists",
                )
                return
            job = await stores.ingestion_job_store.get(input.job_id)
            finished = await run_tracked_sync(
                document_file=document_file,
                document_store=stores.document_store,
                document_file_store=stores.document_file_store,
                chunk_store=stores.chunk_store,
                figure_store=stores.figure_store,
                entity_store=stores.entity_store,
                object_store=object_store,
                ingestion_job_store=stores.ingestion_job_store,
                chunk_artifact_store=stores.chunk_artifact_store,
                parse_path=tmp.name,
                job=job,
            )
            if input.supersedes and finished.state == IngestionJobState.DONE:
                await stores.document_file_store.mark_superseded(
                    input.supersedes, superseded_by_id=input.document_file_id
                )
                await recompute_document_status(
                    input.document_id,
                    document_store=stores.document_store,
                    document_file_store=stores.document_file_store,
                )


@hatchet.task(
    name="ingest-file",
    input_validator=IngestFileInput,
    execution_timeout=_EXECUTION_TIMEOUT,
    schedule_timeout=_SCHEDULE_TIMEOUT,
    retries=0,
)
async def ingest_file_task(input: IngestFileInput, ctx: Context) -> None:
    await _ingest_file(input)


async def reconcile_stale_ingestion_jobs() -> None:
    """Called once from the FastAPI lifespan on startup. Covers the gap
    Hatchet's own worker-loss reassignment can't: that only helps when the
    *worker* dies and the engine survives to reschedule. If the engine didn't
    survive either (the whole compose stack restarting together), a file's job
    is left stuck RUNNING forever — the exact failure `ingestion.jobs`'
    docstring admits to. Re-queues those files instead.

    Best-effort and bounded: a job whose `DocumentFile` is gone is failed out
    rather than re-queued, since there is nothing left to ingest.

    A re-queued file loses its `supersedes` link (it lives on the task payload,
    not the job row), so an orphaned *correction* re-ingests without retiring
    the file it was replacing. That errs the safe way — both stay retrievable
    rather than neither — and the admin can re-issue the supersede. Persisting
    it would mean a column on `ingestion_jobs` for a case only reachable by
    engine loss."""
    cutoff = naive_utcnow() - INGESTION_JOB_STALE_AFTER
    async with get_ingestion_stores() as stores:
        stale = await stores.ingestion_job_store.list_stale_running(
            started_before=cutoff, limit=_STALE_SCAN_LIMIT
        )
        resubmitted = 0
        for job in stale:
            if job.document_file_id is None:
                continue
            document_file = await stores.document_file_store.get(job.document_file_id)
            if document_file is None:
                await stores.ingestion_job_store.finish(
                    job.id,
                    state=IngestionJobState.FAILED,
                    error="document file no longer exists",
                )
                continue
            await ingest_file_task.aio_run_no_wait(
                IngestFileInput(
                    document_id=job.document_id,
                    document_file_id=job.document_file_id,
                    source_uri=document_file.source_uri,
                    job_id=job.id,
                )
            )
            resubmitted += 1
    if resubmitted:
        logger.info("re-queued %d orphaned ingestion job(s)", resubmitted)
