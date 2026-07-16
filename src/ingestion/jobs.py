"""Durable ingestion-job tracking: writes an `IngestionJob` row before any
parse/chunk/embed work starts, so a mid-run crash leaves a durable "running"
state (`GET /ingestion-jobs/{id}` polls this) rather than silence. A real
`kill -9` can't run an except-handler, so `finish(FAILED)` only covers
in-process errors — an outright process kill leaves the job stuck `RUNNING`,
same honest limitation as any other in-process durability marker in this
codebase (e.g. `JobCheckpoint`)."""

import logging

from ai_gateway import AIGateway
from ingestion.sync import sync_document
from observability.otel import open_session
from pkg.utils import uuid7
from storages.interface import (
    ChunkStore,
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
    DocumentStatus,
    IngestionJob,
    IngestionJobState,
    TraceSessionKind,
)

logger = logging.getLogger(__name__)


async def ensure_document_placeholder(
    *,
    source_uri: str,
    title: str | None,
    collection_id: str | None,
    document_store: DocumentStore,
    owner_user_id: str | None = None,
) -> Document:
    """Creates the `Document` row (idempotent on `source_uri`) and, only on
    first creation, grants default ACL rows: a `ROLE:authenticated` grant so
    the document stays visible to every signed-in user under the current
    shared-knowledge-base default, plus (when `owner_user_id` is given, i.e.
    a real API upload rather than the auth-less `just ingest` CLI) a
    `USER:<owner_user_id>` grant so the uploader keeps access even if an
    admin later revokes the role grant to restrict this document."""
    existing = await document_store.get_by_source_uri(source_uri)
    if existing is not None:
        return existing
    document = await document_store.upsert(
        Document(
            id=uuid7(),
            collection_id=collection_id,
            source_uri=source_uri,
            title=title,
            status=DocumentStatus.PENDING,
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


async def create_pending_job(
    *, document_id: str, ingestion_job_store: IngestionJobStore
) -> IngestionJob:
    """Writes the `IngestionJob` row synchronously, before any parse/chunk/
    embed work starts — split out from `run_tracked_sync` so an API caller
    (`api.documents.create_document`) can hand the job id back to the client
    in the same response that queues the actual work in the background."""
    return await ingestion_job_store.create(
        IngestionJob(id=uuid7(), document_id=document_id, state=IngestionJobState.RUNNING)
    )


async def run_tracked_sync(
    *,
    document: Document,
    document_store: DocumentStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    ingestion_job_store: IngestionJobStore,
    gateway: AIGateway | None = None,
    parse_path: str | None = None,
    job: IngestionJob | None = None,
) -> IngestionJob:
    if job is None:
        job = await create_pending_job(
            document_id=document.id, ingestion_job_store=ingestion_job_store
        )
    async with open_session(TraceSessionKind.INGESTION) as session_id:
        if session_id:
            await ingestion_job_store.set_trace_session_id(job.id, session_id)
        try:
            await sync_document(
                source_uri=document.source_uri,
                title=document.title,
                collection_id=document.collection_id,
                document_store=document_store,
                chunk_store=chunk_store,
                figure_store=figure_store,
                entity_store=entity_store,
                object_store=object_store,
                gateway=gateway,
                parse_path=parse_path,
            )
        except Exception as exc:  # noqa: BLE001 — recorded on the job row, not swallowed
            logger.exception("run_tracked_sync: ingestion failed for %s", document.source_uri)
            # sync_document already marks the document FAILED for an
            # EmbeddingFailure; anything raised before that (parse/chunk/enrich)
            # otherwise leaves it stranded at PENDING/PROCESSING with no visible
            # failure state on GET /documents.
            if document.status != DocumentStatus.READY:
                await document_store.set_status(document.id, status=DocumentStatus.FAILED)
            return await ingestion_job_store.finish(
                job.id, state=IngestionJobState.FAILED, error=str(exc)
            )
    return await ingestion_job_store.finish(job.id, state=IngestionJobState.DONE)


async def create_and_run_tracked_sync(
    *,
    source_uri: str,
    title: str | None,
    collection_id: str | None,
    document_store: DocumentStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    ingestion_job_store: IngestionJobStore,
    gateway: AIGateway | None = None,
) -> tuple[Document, IngestionJob]:
    document = await ensure_document_placeholder(
        source_uri=source_uri,
        title=title,
        collection_id=collection_id,
        document_store=document_store,
    )
    job = await run_tracked_sync(
        document=document,
        document_store=document_store,
        chunk_store=chunk_store,
        figure_store=figure_store,
        entity_store=entity_store,
        object_store=object_store,
        ingestion_job_store=ingestion_job_store,
        gateway=gateway,
    )
    return document, job
