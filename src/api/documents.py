"""Document ingestion endpoints: register an already-uploaded `/files/<key>`
for ingestion, list/track documents, and poll a job's status. The actual
parse/chunk/embed pipeline (`ingestion.jobs.run_tracked_sync`) runs via
`BackgroundTasks` with its own DB session — it outlives the request that
triggers it. The `IngestionJob` row itself is created synchronously (before
the background task starts), so `POST /documents` can hand its id straight
back to the client instead of leaving it undiscoverable until the job
finishes."""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from api.schemas import (
    DocumentPage,
    DocumentRequest,
    DocumentResponse,
    GraphEdge,
    GraphNode,
    IngestionJobResponse,
    KnowledgeGraphResponse,
    RenameDocumentRequest,
)
from api.service import object_key_from_path
from auth import get_current_admin, get_current_user
from ingestion.jobs import create_pending_job, ensure_document_placeholder, run_tracked_sync
from middlewares import user_id_var
from storages import (
    DocumentStore,
    EntityStore,
    FigureStore,
    IngestionJobStore,
    ObjectStore,
    UploadedFileStore,
    User,
    get_document_store_dep,
    get_entity_store_dep,
    get_figure_store_dep,
    get_ingestion_job_store_dep,
    get_uploaded_file_store,
)
from storages.postgres.models import IngestionJob
from storages.postgres.session import new_session_factory
from storages.postgres.store import (
    PostgresChunkStore,
    PostgresDocumentStore,
    PostgresEntityStore,
    PostgresFigureStore,
    PostgresIngestionJobStore,
)
from storages.providers import get_object_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])

DEFAULT_DOCUMENT_LIST_LIMIT = 20


def _document_response(document, *, latest_job_id: str | None = None) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        collection_id=document.collection_id,
        source_uri=document.source_uri,
        title=document.title,
        mime=document.mime,
        status=document.status,
        page_count=document.page_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
        latest_job_id=latest_job_id,
    )


async def _ingest_in_background(
    *, source_uri: str, title: str | None, collection_id: str | None, job: IngestionJob
) -> None:
    """Opens its own DB session (the triggering request has already
    returned) and hydrates the uploaded object's bytes into a temp file for
    Docling to parse (source_uri itself is a `/files/<key>` path, not a
    filesystem path). `job` was already created synchronously by the
    request handler — this only runs the pipeline and finishes it."""
    object_store = await get_object_store()
    key = object_key_from_path(source_uri)
    try:
        data, _content_type = await object_store.get(key)
    except Exception:  # noqa: BLE001 — nothing to ingest without the bytes
        logger.exception("background ingestion: failed to fetch %s", source_uri)
        async with new_session_factory()() as session:
            await PostgresIngestionJobStore(session).finish(
                job.id, state="FAILED", error="failed to fetch uploaded object"
            )
        return

    with tempfile.NamedTemporaryFile(suffix=Path(key).suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        async with new_session_factory()() as session:
            document_store = PostgresDocumentStore(session)
            chunk_store = PostgresChunkStore(session)
            figure_store = PostgresFigureStore(session)
            entity_store = PostgresEntityStore(session)
            ingestion_job_store = PostgresIngestionJobStore(session)
            document = await ensure_document_placeholder(
                source_uri=source_uri,
                title=title,
                collection_id=collection_id,
                document_store=document_store,
            )
            await run_tracked_sync(
                document=document,
                document_store=document_store,
                chunk_store=chunk_store,
                figure_store=figure_store,
                entity_store=entity_store,
                object_store=object_store,
                ingestion_job_store=ingestion_job_store,
                parse_path=tmp.name,
                job=job,
            )


@router.post("/documents", response_model=DocumentResponse, status_code=202)
async def create_document(
    body: DocumentRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    document_store: DocumentStore = Depends(get_document_store_dep),
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
) -> DocumentResponse:
    """Registers `body.source_uri` (a `/files/<key>` path from a prior
    `POST /files`) for ingestion, creates the tracking `IngestionJob` row
    synchronously, and queues the pipeline itself in the background. Poll
    `GET /ingestion-jobs/{latest_job_id}` (from this response) for
    completion."""
    user_id_var.set(str(current_user.id))
    object_key_from_path(body.source_uri)  # validates the path shape early, 400 on garbage
    document = await ensure_document_placeholder(
        source_uri=body.source_uri,
        title=body.title,
        collection_id=body.collection_id,
        document_store=document_store,
        owner_user_id=str(current_user.id),
    )
    job = await create_pending_job(document_id=document.id, ingestion_job_store=ingestion_job_store)
    background_tasks.add_task(
        _ingest_in_background,
        source_uri=body.source_uri,
        title=body.title,
        collection_id=body.collection_id,
        job=job,
    )
    return _document_response(document, latest_job_id=job.id)


@router.get("/documents", response_model=DocumentPage)
async def list_documents(
    collection_id: str | None = Query(None),
    limit: int = Query(DEFAULT_DOCUMENT_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    document_store: DocumentStore = Depends(get_document_store_dep),
) -> DocumentPage:
    user_id_var.set(str(current_user.id))
    rows, has_more, total = await document_store.list_documents(
        collection_id=collection_id, limit=limit, offset=offset
    )
    return DocumentPage(
        items=[_document_response(row) for row in rows], has_more=has_more, total=total
    )


@router.patch("/documents/{document_id}", status_code=204)
async def rename_document(
    document_id: str,
    body: RenameDocumentRequest,
    current_user: User = Depends(get_current_admin),
    document_store: DocumentStore = Depends(get_document_store_dep),
) -> None:
    """Admin-only, same reasoning as `delete_document` — `Document` carries
    no owner to check against."""
    document = await document_store.rename(document_id, body.title)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_admin),
    document_store: DocumentStore = Depends(get_document_store_dep),
    figure_store: FigureStore = Depends(get_figure_store_dep),
    object_store: ObjectStore = Depends(get_object_store),
    uploaded_file_store: UploadedFileStore = Depends(get_uploaded_file_store),
) -> None:
    """Deletes a document and everything derived from it: DB rows (chunks,
    figures, knowledge-graph entities/relations, ingestion jobs, ACLs) are
    deleted by `DocumentStore.delete`; the figure crops and the original
    uploaded file are removed from `ObjectStore`, best-effort, since an
    orphaned blob is harmless but a blocked delete on a flaky object store
    isn't worth failing the request over. The source file's `UploadedFile`
    metadata row is deleted too — leaving it would make `GET /files/{key}`
    500 (blob gone, row still pointing at it) instead of 404ing. Admin-only —
    `Document` carries no owner to check against."""
    document = await document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
    figures = await figure_store.list_for_document(document_id)
    source_key = object_key_from_path(document.source_uri)
    await document_store.delete(document_id)
    await uploaded_file_store.delete_by_key(source_key)
    for key in [*(figure.object_key for figure in figures), source_key]:
        try:
            await object_store.delete(key)
        except Exception:  # noqa: BLE001 — an orphaned blob is harmless, don't fail the delete
            logger.exception(
                "failed to delete object store blob %s for document %s", key, document_id
            )


@router.get("/documents/{document_id}/knowledge-graph", response_model=KnowledgeGraphResponse)
async def get_document_knowledge_graph(
    document_id: str,
    current_user: User = Depends(get_current_user),
    entity_store: EntityStore = Depends(get_entity_store_dep),
) -> KnowledgeGraphResponse:
    """The document-scoped entity/relation graph extracted at ingestion time
    (`ingestion.entities`) — visualization only, an empty graph (not a 404)
    for a document that hasn't finished ingesting or extracted nothing."""
    user_id_var.set(str(current_user.id))
    entities, relations = await entity_store.get_graph_for_document(document_id)
    nodes = [
        GraphNode(id=entity.id, label=entity.name, type=entity.type, description=entity.description)
        for entity in entities
    ]
    edges = [
        GraphEdge(
            source=relation.source_entity_id,
            target=relation.target_entity_id,
            relation=relation.relation,
            description=relation.description,
        )
        for relation in relations
    ]
    return KnowledgeGraphResponse(nodes=nodes, edges=edges)


@router.get("/ingestion-jobs/{job_id}", response_model=IngestionJobResponse)
async def get_ingestion_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
) -> IngestionJobResponse:
    user_id_var.set(str(current_user.id))
    job = await ingestion_job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job {job_id!r} not found")
    return IngestionJobResponse(
        id=job.id,
        document_id=job.document_id,
        state=job.state,
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )
