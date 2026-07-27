"""Durable ingestion-job tracking: writes an `IngestionJob` row (one per
file) before any parse/chunk/embed work starts, so a mid-run crash leaves a
durable "running" state (`GET /ingestion-jobs/{id}` polls this) rather than
silence. A real `kill -9` can't run an except-handler, so `finish(FAILED)`
only covers in-process errors — an outright process kill leaves the job stuck
`RUNNING`, same honest limitation as any other in-process durability marker in
this codebase (e.g. `JobCheckpoint`).

A `Document` is a *container* of one or more `DocumentFile`s: creating the
container (with its ACL) is separate from registering each file, and each
file is ingested by its own tracked run."""

import logging
from datetime import date

from ai_gateway import AIGateway
from ingestion.sync import recompute_document_status, sync_document_file
from observability.otel import open_session
from pkg.utils import uuid7
from storages.interface import (
    ChunkArtifactStore,
    ChunkStore,
    DocumentFileStore,
    DocumentStore,
    EntityStore,
    FigureStore,
    IngestionJobStore,
    ObjectStore,
)
from storages.postgres.models import (
    AUTHENTICATED_ROLE_PRINCIPAL_ID,
    Document,
    DocumentAclPrincipalType,
    DocumentFile,
    DocumentStatus,
    IngestionJob,
    IngestionJobState,
    TraceSessionKind,
)

logger = logging.getLogger(__name__)


async def ensure_document_container(
    *,
    title: str | None,
    collection_id: str | None,
    document_store: DocumentStore,
    owner_user_id: str | None = None,
) -> Document:
    """Creates the `Document` container row and grants default ACL rows: a
    `ROLE:authenticated` grant so the document stays visible to every
    signed-in user under the current shared-knowledge-base default, plus (when
    `owner_user_id` is given, i.e. a real API upload rather than the auth-less
    `just ingest` CLI) a `USER:<owner_user_id>` grant so the uploader keeps
    access even if an admin later revokes the role grant to restrict this
    document. ACL is document-level — files inherit the container's grants."""
    document = await document_store.create(
        Document(
            id=uuid7(), collection_id=collection_id, title=title, status=DocumentStatus.PENDING
        )
    )
    await document_store.grant_acl(
        document.id,
        principal_type=DocumentAclPrincipalType.ROLE,
        principal_id=AUTHENTICATED_ROLE_PRINCIPAL_ID,
    )
    if owner_user_id is not None:
        await document_store.grant_acl(
            document.id, principal_type=DocumentAclPrincipalType.USER, principal_id=owner_user_id
        )
    return document


async def ensure_document_file(
    *,
    document_id: str,
    source_uri: str,
    title: str | None,
    filename: str | None = None,
    valid_from: date | None = None,
    document_file_store: DocumentFileStore,
) -> DocumentFile:
    """Creates a `DocumentFile` row (idempotent on `source_uri` — the same
    upload registered twice reuses the existing file row, `valid_from`
    included: correcting an existing file's as-of date goes through
    `DocumentFileStore.set_valid_from`, which re-ingests, rather than being a
    silent side effect of re-registering it)."""
    existing = await document_file_store.get_by_source_uri(source_uri)
    if existing is not None:
        return existing
    return await document_file_store.create(
        DocumentFile(
            id=uuid7(),
            document_id=document_id,
            source_uri=source_uri,
            title=title,
            filename=filename,
            valid_from=valid_from,
            status=DocumentStatus.PENDING,
        )
    )


async def create_pending_job(
    *, document_id: str, document_file_id: str, ingestion_job_store: IngestionJobStore
) -> IngestionJob:
    """Writes the `IngestionJob` row synchronously, before any parse/chunk/
    embed work starts — split out from `run_tracked_sync` so an API caller
    (`api.documents.create_document`) can hand the job id back to the client
    in the same response that queues the actual work in the background."""
    return await ingestion_job_store.create(
        IngestionJob(
            id=uuid7(),
            document_id=document_id,
            document_file_id=document_file_id,
            state=IngestionJobState.RUNNING,
        )
    )


async def run_tracked_sync(
    *,
    document_file: DocumentFile,
    document_store: DocumentStore,
    document_file_store: DocumentFileStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    ingestion_job_store: IngestionJobStore,
    chunk_artifact_store: ChunkArtifactStore | None = None,
    gateway: AIGateway | None = None,
    parse_path: str | None = None,
    job: IngestionJob | None = None,
) -> IngestionJob:
    if job is None:
        job = await create_pending_job(
            document_id=document_file.document_id,
            document_file_id=document_file.id,
            ingestion_job_store=ingestion_job_store,
        )
    async with open_session(TraceSessionKind.INGESTION) as session_id:
        if session_id:
            await ingestion_job_store.set_trace_session_id(job.id, session_id)
        try:
            await sync_document_file(
                document_file=document_file,
                document_store=document_store,
                document_file_store=document_file_store,
                chunk_store=chunk_store,
                figure_store=figure_store,
                entity_store=entity_store,
                object_store=object_store,
                chunk_artifact_store=chunk_artifact_store,
                gateway=gateway,
                parse_path=parse_path,
            )
        except Exception as exc:  # noqa: BLE001 — recorded on the job row, not swallowed
            logger.exception("run_tracked_sync: ingestion failed for %s", document_file.source_uri)
            # sync_document_file already marks the file FAILED for an
            # EmbeddingFailure; anything raised before that (parse/chunk/enrich)
            # otherwise leaves it stranded at PENDING/PROCESSING with no visible
            # failure state, so mark it FAILED here and roll the container up.
            current = await document_file_store.get(document_file.id)
            if current is not None and current.status != DocumentStatus.READY:
                await document_file_store.set_status(document_file.id, status=DocumentStatus.FAILED)
                await recompute_document_status(
                    document_file.document_id,
                    document_store=document_store,
                    document_file_store=document_file_store,
                )
            return await ingestion_job_store.finish(
                job.id, state=IngestionJobState.FAILED, error=str(exc)
            )
    return await ingestion_job_store.finish(job.id, state=IngestionJobState.DONE)


async def create_and_run_tracked_sync(
    *,
    source_uris: list[str],
    title: str | None,
    collection_id: str | None,
    document_store: DocumentStore,
    document_file_store: DocumentFileStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    ingestion_job_store: IngestionJobStore,
    chunk_artifact_store: ChunkArtifactStore | None = None,
    gateway: AIGateway | None = None,
    owner_user_id: str | None = None,
) -> tuple[Document, list[IngestionJob]]:
    """Convenience wrapper (create container + N files + ingest each) — used
    by the `just ingest` CLI, which passes a single local filesystem path as
    the only source_uri (parsed directly, no object-store hydration)."""
    document = await ensure_document_container(
        title=title,
        collection_id=collection_id,
        document_store=document_store,
        owner_user_id=owner_user_id,
    )
    jobs: list[IngestionJob] = []
    for source_uri in source_uris:
        document_file = await ensure_document_file(
            document_id=document.id,
            source_uri=source_uri,
            title=title,
            document_file_store=document_file_store,
        )
        jobs.append(
            await run_tracked_sync(
                document_file=document_file,
                document_store=document_store,
                document_file_store=document_file_store,
                chunk_store=chunk_store,
                figure_store=figure_store,
                entity_store=entity_store,
                object_store=object_store,
                ingestion_job_store=ingestion_job_store,
                chunk_artifact_store=chunk_artifact_store,
                gateway=gateway,
            )
        )
    return document, jobs
