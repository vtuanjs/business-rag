"""Document ingestion endpoints: create a document (a container of one or
more uploaded `/files/<key>` files), list/track documents, manage a document's
files (sub-documents), and poll a job's status. The actual parse/chunk/embed
pipeline runs on the Hatchet worker, one task per file (`ingestion.tasks`) —
not in this process, so a deploy or restart can't kill an upload mid-parse.
Each file's `IngestionJob` row is created synchronously (before its task is
dispatched), so the triggering request can hand a job id straight back to the
client instead of leaving it undiscoverable until the job finishes.

These routes therefore need a running worker (`just worker`) to make progress:
with none registered, the engine parks `ingest-file` tasks as Queued and a
document sits PENDING — the same operational contract chat already has under
ADR 0020."""

import logging
from datetime import date
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from api.schemas import (
    AddDocumentFilesRequest,
    DocumentFileListResponse,
    DocumentFileResponse,
    DocumentPage,
    DocumentRequest,
    DocumentResponse,
    GraphEdge,
    GraphNode,
    IngestionJobResponse,
    KnowledgeGraphResponse,
    RenameDocumentFileRequest,
    RenameDocumentRequest,
    SetValidFromRequest,
)
from api.service import object_key_from_path
from auth import get_current_admin, get_current_user
from ingestion.jobs import (
    create_pending_job,
    ensure_document_container,
    ensure_document_file,
)
from ingestion.sync import recompute_document_status
from ingestion.tasks import IngestFileInput, ingest_file_task
from middlewares import user_id_var
from storages import (
    Document,
    DocumentFile,
    DocumentFileStore,
    DocumentStore,
    EntityStore,
    FigureStore,
    IngestionJobStore,
    ObjectStore,
    UploadedFileStore,
    User,
    get_document_file_store_dep,
    get_document_store_dep,
    get_entity_store_dep,
    get_figure_store_dep,
    get_ingestion_job_store_dep,
    get_uploaded_file_store,
)
from storages.postgres.models import IngestionJob
from storages.providers import get_object_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])

DEFAULT_DOCUMENT_LIST_LIMIT = 20


def _document_response(
    document: Document, *, file_count: int = 0, latest_job_id: str | None = None
) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        collection_id=document.collection_id,
        source_uri=document.source_uri,
        title=document.title,
        mime=document.mime,
        status=document.status,
        page_count=document.page_count,
        file_count=file_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
        latest_job_id=latest_job_id,
    )


def _document_file_response(
    document_file: DocumentFile, *, latest_job_id: str | None = None
) -> DocumentFileResponse:
    return DocumentFileResponse(
        id=document_file.id,
        document_id=document_file.document_id,
        source_uri=document_file.source_uri,
        title=document_file.title,
        filename=document_file.filename,
        mime=document_file.mime,
        status=document_file.status,
        page_count=document_file.page_count,
        valid_from=document_file.valid_from,
        superseded_by_id=document_file.superseded_by_id,
        created_at=document_file.created_at,
        updated_at=document_file.updated_at,
        latest_job_id=latest_job_id,
    )


async def _queue_ingestion(
    *,
    document_id: str,
    document_file_id: str,
    source_uri: str,
    job: IngestionJob,
    supersedes: str | None = None,
) -> None:
    """Dispatches one file's pipeline to the Hatchet worker (`ingestion.tasks`).

    `job` was already created synchronously by the request handler, so the
    caller can hand back a pollable id in the same response — this only queues
    the work. The dispatch itself is awaited (it's a fast enqueue, not the
    pipeline), so a queue failure surfaces to the caller as a 5xx rather than
    leaving a job row that nothing will ever pick up."""
    await ingest_file_task.aio_run_no_wait(
        IngestFileInput(
            document_id=document_id,
            document_file_id=document_file_id,
            source_uri=source_uri,
            job_id=job.id,
            supersedes=supersedes,
        )
    )


async def _register_files(
    *,
    document: Document,
    source_uris: list[str],
    valid_from: date | None = None,
    supersedes: str | None = None,
    document_file_store: DocumentFileStore,
    ingestion_job_store: IngestionJobStore,
) -> list[tuple[DocumentFile, IngestionJob]]:
    """Creates a `DocumentFile` + tracking `IngestionJob` per source_uri and
    dispatches one ingest task each. Returns the (file, job) pairs
    in request order. `valid_from` applies to every file in the batch.

    `supersedes` is handed to the *last* file's task only, so the replaced
    file is marked once — after the whole batch is in — rather than going
    stale as soon as the first of several replacement files lands."""
    registered: list[tuple[DocumentFile, IngestionJob]] = []
    for source_uri in source_uris:
        filename = Path(object_key_from_path(source_uri)).name
        document_file = await ensure_document_file(
            document_id=document.id,
            source_uri=source_uri,
            title=filename,
            filename=filename,
            valid_from=valid_from,
            document_file_store=document_file_store,
        )
        job = await create_pending_job(
            document_id=document.id,
            document_file_id=document_file.id,
            ingestion_job_store=ingestion_job_store,
        )
        await _queue_ingestion(
            document_id=document.id,
            document_file_id=document_file.id,
            source_uri=source_uri,
            job=job,
            supersedes=supersedes if source_uri == source_uris[-1] else None,
        )
        registered.append((document_file, job))
    return registered


@router.post("/documents", response_model=DocumentResponse, status_code=202)
async def create_document(
    body: DocumentRequest,
    current_user: User = Depends(get_current_user),
    document_store: DocumentStore = Depends(get_document_store_dep),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
) -> DocumentResponse:
    """Creates a document container from one or more `/files/<key>` paths
    (from prior `POST /files` calls), registers a tracking `IngestionJob` per
    file synchronously, and queues each file's pipeline in the background.
    Poll `GET /ingestion-jobs/{latest_job_id}` (from this response) — or
    `GET /documents/{id}/files` — for completion. A resubmit of already-known
    files returns their existing container instead of creating a duplicate."""
    user_id_var.set(str(current_user.id))
    for source_uri in body.source_uris:
        object_key_from_path(source_uri)  # validates each path shape early, 400 on garbage

    # Idempotency: if the files were already registered (e.g. a client retry),
    # reuse their container rather than orphaning a fresh empty one.
    existing_file = await document_file_store.get_by_source_uri(body.source_uris[0])
    if existing_file is not None:
        document = await document_store.get(existing_file.document_id)
        if document is not None:
            files = await document_file_store.list_for_document(document.id)
            return _document_response(document, file_count=len(files))

    document = await ensure_document_container(
        title=body.title,
        collection_id=body.collection_id,
        document_store=document_store,
        owner_user_id=str(current_user.id),
    )
    registered = await _register_files(
        document=document,
        source_uris=body.source_uris,
        valid_from=body.valid_from,
        document_file_store=document_file_store,
        ingestion_job_store=ingestion_job_store,
    )
    first_job_id = registered[0][1].id if registered else None
    return _document_response(document, file_count=len(registered), latest_job_id=first_job_id)


@router.get("/documents", response_model=DocumentPage)
async def list_documents(
    collection_id: str | None = Query(None),
    limit: int = Query(DEFAULT_DOCUMENT_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    document_store: DocumentStore = Depends(get_document_store_dep),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
) -> DocumentPage:
    user_id_var.set(str(current_user.id))
    rows, has_more, total = await document_store.list_documents(
        collection_id=collection_id, limit=limit, offset=offset
    )
    items = []
    for row in rows:
        files = await document_file_store.list_for_document(row.id)
        items.append(_document_response(row, file_count=len(files)))
    return DocumentPage(items=items, has_more=has_more, total=total)


@router.get("/documents/{document_id}/files", response_model=DocumentFileListResponse)
async def list_document_files(
    document_id: str,
    current_user: User = Depends(get_current_user),
    document_store: DocumentStore = Depends(get_document_store_dep),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
) -> DocumentFileListResponse:
    """Every file (sub-document) of a document container, oldest first."""
    user_id_var.set(str(current_user.id))
    document = await document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
    files = await document_file_store.list_for_document(document_id)
    return DocumentFileListResponse(items=[_document_file_response(f) for f in files])


@router.post(
    "/documents/{document_id}/files", response_model=DocumentFileListResponse, status_code=202
)
async def add_document_files(
    document_id: str,
    body: AddDocumentFilesRequest,
    current_user: User = Depends(get_current_admin),
    document_store: DocumentStore = Depends(get_document_store_dep),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
) -> DocumentFileListResponse:
    """Adds one or more files (sub-documents) to an existing document and
    ingests them in the background. Admin-only — a `Document` carries no owner
    to check against (same reasoning as rename/delete).

    With `supersedes`, this is the correction path: the named existing file is
    marked replaced once the new file(s) ingest successfully, dropping out of
    retrieval while its rows survive for audit."""
    user_id_var.set(str(current_user.id))
    document = await document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
    for source_uri in body.source_uris:
        object_key_from_path(source_uri)  # validates each path shape early, 400 on garbage
    if body.supersedes is not None:
        # Validated before any work is queued: a bad id discovered in the
        # background task would leave the new file ingested and the stale one
        # still live, with nothing surfaced to the caller.
        superseded = await document_file_store.get(body.supersedes)
        if superseded is None or superseded.document_id != document_id:
            raise HTTPException(
                status_code=404,
                detail=f"Document file {body.supersedes!r} not found on document {document_id!r}",
            )
        if body.supersedes in {
            f.id
            for f in await document_file_store.list_for_document(document_id)
            if f.source_uri in set(body.source_uris)
        }:
            raise HTTPException(status_code=400, detail="a document file cannot supersede itself")
    registered = await _register_files(
        document=document,
        source_uris=body.source_uris,
        valid_from=body.valid_from,
        supersedes=body.supersedes,
        document_file_store=document_file_store,
        ingestion_job_store=ingestion_job_store,
    )
    job_by_file = {file.id: job.id for file, job in registered}
    await recompute_document_status(
        document_id, document_store=document_store, document_file_store=document_file_store
    )
    files = await document_file_store.list_for_document(document_id)
    return DocumentFileListResponse(
        items=[_document_file_response(f, latest_job_id=job_by_file.get(f.id)) for f in files]
    )


@router.delete("/documents/{document_id}/files/{file_id}", status_code=204)
async def delete_document_file(
    document_id: str,
    file_id: str,
    current_user: User = Depends(get_current_admin),
    document_store: DocumentStore = Depends(get_document_store_dep),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
    figure_store: FigureStore = Depends(get_figure_store_dep),
    object_store: ObjectStore = Depends(get_object_store),
    uploaded_file_store: UploadedFileStore = Depends(get_uploaded_file_store),
) -> None:
    """Removes one file (sub-document) from a document: its chunks/figures/
    entities and the `DocumentFile` row (DB), plus the figure crops and the
    original uploaded file (`ObjectStore` + `UploadedFile`), best-effort. The
    container's aggregate status is then recomputed. Admin-only."""
    document_file = await document_file_store.get(file_id)
    if document_file is None or document_file.document_id != document_id:
        raise HTTPException(
            status_code=404, detail=f"File {file_id!r} not found on document {document_id!r}"
        )
    figures = await figure_store.list_for_document_file(file_id)
    source_key = object_key_from_path(document_file.source_uri)
    await document_file_store.delete_with_children(file_id)
    await uploaded_file_store.delete_by_key(source_key)
    for key in [*(figure.object_key for figure in figures), source_key]:
        try:
            await object_store.delete(key)
        except Exception:  # noqa: BLE001 — an orphaned blob is harmless, don't fail the delete
            logger.exception("failed to delete object store blob %s for file %s", key, file_id)
    await recompute_document_status(
        document_id, document_store=document_store, document_file_store=document_file_store
    )


@router.patch("/documents/{document_id}/files/{file_id}", status_code=204)
async def rename_document_file(
    document_id: str,
    file_id: str,
    body: RenameDocumentFileRequest,
    current_user: User = Depends(get_current_admin),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
) -> None:
    """Sets one file's (sub-document's) display title. Admin-only, same
    reasoning as `delete_document_file` — a `DocumentFile` carries no owner
    to check against. 404 if the file isn't on this document."""
    document_file = await document_file_store.get(file_id)
    if document_file is None or document_file.document_id != document_id:
        raise HTTPException(
            status_code=404, detail=f"File {file_id!r} not found on document {document_id!r}"
        )
    await document_file_store.rename(file_id, body.title)


@router.put(
    "/documents/{document_id}/files/{file_id}/valid-from",
    response_model=IngestionJobResponse,
    status_code=202,
)
async def set_document_file_valid_from(
    document_id: str,
    file_id: str,
    body: SetValidFromRequest,
    current_user: User = Depends(get_current_admin),
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
) -> IngestionJobResponse:
    """Corrects one file's as-of date and re-ingests it. Admin-only, same
    reasoning as `rename_document_file`. 404 if the file isn't on this
    document.

    Returns 202 with a tracking job rather than 204: the date is embedded
    into every chunk's `context_header`, so it only reaches retrieval once
    the file's chunks are rebuilt — a full re-parse/chunk/enrich/embed pass,
    not a metadata write. `ingestion.sync`'s content-hash skip covers
    `valid_from`, so this genuinely re-embeds instead of no-oping."""
    user_id_var.set(str(current_user.id))
    document_file = await document_file_store.get(file_id)
    if document_file is None or document_file.document_id != document_id:
        raise HTTPException(
            status_code=404, detail=f"File {file_id!r} not found on document {document_id!r}"
        )
    await document_file_store.set_valid_from(file_id, body.valid_from)
    job = await create_pending_job(
        document_id=document_id,
        document_file_id=file_id,
        ingestion_job_store=ingestion_job_store,
    )
    await _queue_ingestion(
        document_id=document_id,
        document_file_id=file_id,
        source_uri=document_file.source_uri,
        job=job,
    )
    return IngestionJobResponse(
        id=job.id,
        document_id=job.document_id,
        state=job.state,
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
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
    document_file_store: DocumentFileStore = Depends(get_document_file_store_dep),
    figure_store: FigureStore = Depends(get_figure_store_dep),
    object_store: ObjectStore = Depends(get_object_store),
    uploaded_file_store: UploadedFileStore = Depends(get_uploaded_file_store),
) -> None:
    """Deletes a document and everything derived from it: DB rows (files,
    chunks, figures, knowledge-graph entities/relations, ingestion jobs, ACLs)
    are deleted by `DocumentStore.delete`; every file's figure crops and its
    original uploaded file are removed from `ObjectStore`, best-effort, since
    an orphaned blob is harmless but a blocked delete on a flaky object store
    isn't worth failing the request over. Each source file's `UploadedFile`
    metadata row is deleted too — leaving it would make `GET /files/{key}`
    500 (blob gone, row still pointing at it) instead of 404ing. Admin-only —
    `Document` carries no owner to check against."""
    document = await document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
    files = await document_file_store.list_for_document(document_id)
    figures = await figure_store.list_for_document(document_id)
    source_keys = [object_key_from_path(f.source_uri) for f in files]
    await document_store.delete(document_id)
    for source_key in source_keys:
        await uploaded_file_store.delete_by_key(source_key)
    for key in [*(figure.object_key for figure in figures), *source_keys]:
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
