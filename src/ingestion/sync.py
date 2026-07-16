"""The core sync loop: sha256 `content_hash` (computed over
`parsed.markdown()`, not raw bytes) → unchanged hash = skip entirely (zero
embed calls); changed = upsert `documents` row + replace all child `chunks`
wholesale via `ChunkStore.replace_for_document`. Deliberately diverges from
the tool/example catalog's best-effort embedding: any embedding failure
marks the whole document `FAILED` and re-raises — a systemic embedding
failure must abort loudly, not persist a null vector and silently degrade
retrieval quality for the whole document."""

import hashlib
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ingestion.chunk import ChunkRecord, chunk_document
from ingestion.entities import build_entity_rows, extract_entities
from ingestion.enrich import enrich_chunks
from ingestion.figures import extract_figures
from ingestion.parse import ParsedDocument, parse_document
from observability.otel import observe
from pkg.utils import uuid7
from settings import RagSettings, get_settings
from storages.interface import ChunkStore, DocumentStore, EntityStore, FigureStore, ObjectStore
from storages.postgres.models import Chunk, Document, DocumentStatus, Figure, SpanKind

logger = logging.getLogger(__name__)


class EmbeddingFailure(RuntimeError):
    """Raised when a chunk's embedding call returns `None` (model
    unavailable) or raises — wrapped so `sync_document` can catch one
    exception type regardless of which failure mode occurred."""


@dataclass
class SyncResult:
    document: Document
    skipped: bool
    chunk_count: int
    figure_count: int
    entity_count: int


def _content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


@observe("ingestion.embed", kind=SpanKind.FLOW_METHOD)
async def _embed_chunks(
    records: list[ChunkRecord], *, document_id: str, settings: RagSettings
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for record in records:
        embed_text_input = (
            f"{record.context_header}\n\n{record.text}" if record.context_header else record.text
        )
        try:
            embedding = await embed_text(
                embed_text_input,
                model_chain=settings.rag_embedding_model_chain,
                is_query=False,
            )
        except Exception as exc:  # noqa: BLE001 — normalized to EmbeddingFailure below
            raise EmbeddingFailure(f"chunk {record.ordinal} embed call raised: {exc}") from exc
        if embedding is None:
            raise EmbeddingFailure(
                f"chunk {record.ordinal} embedding unavailable (model not loaded?)"
            )
        chunks.append(
            Chunk(
                document_id=document_id,
                ordinal=record.ordinal,
                text=record.text,
                context_header=record.context_header,
                embedding=embedding,
                page_no=record.page_no,
                section_path=record.section_path,
                figure_key=record.figure_key,
            )
        )
    return chunks


@observe("ingestion.sync_document", kind=SpanKind.INGESTION)
async def sync_document(
    *,
    source_uri: str,
    title: str | None,
    collection_id: str | None,
    document_store: DocumentStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    gateway: AIGateway | None = None,
    parse_path: str | None = None,
    parse: Callable[[str], ParsedDocument] = parse_document,
    chunk: Callable[[ParsedDocument], list[ChunkRecord]] = chunk_document,
    enrich: Callable[..., Awaitable[list[ChunkRecord]]] = enrich_chunks,
    process_figures: Callable[..., Awaitable[list[Figure]]] = extract_figures,
    process_entities: Callable[..., Awaitable[tuple[list, list]]] = extract_entities,
) -> SyncResult:
    """Parses, chunks, enriches, embeds, and upserts one document. Every
    stage is an injectable callable (defaults to the real Docling-backed
    implementations) so this can be exercised offline in tests. Raises
    `EmbeddingFailure` (after marking the document `FAILED`) if any chunk
    fails to embed.

    `source_uri` is the persistent reference stored on `Document` (e.g. a
    `/files/<key>` upload path, deduped/displayed by) — not necessarily
    something Docling can open directly. `parse_path`, when given, is what's
    actually handed to `parse` instead (e.g. a local temp file the caller
    hydrated an uploaded object's bytes into); defaults to `source_uri` for
    callers (like `ingestion.cli`) where the two are the same thing."""
    parsed = parse(parse_path or source_uri)
    markdown = parsed.markdown()
    content_hash = _content_hash(markdown)

    existing = await document_store.get_by_source_uri(source_uri)
    if existing is not None and existing.content_hash == content_hash:
        return SyncResult(
            document=existing, skipped=True, chunk_count=0, figure_count=0, entity_count=0
        )

    document = Document(
        id=existing.id if existing else uuid7(),
        collection_id=collection_id,
        source_uri=source_uri,
        title=title,
        content_hash=content_hash,
        status=DocumentStatus.PROCESSING,
        page_count=parsed.page_count,
    )
    document = await document_store.upsert(document)

    try:
        records = chunk(parsed)
        records = await enrich(records, document_title=title or source_uri, gateway=gateway)
        figures = await process_figures(
            parsed, records, document_id=document.id, object_store=object_store, gateway=gateway
        )
        entity_records, relation_records = await process_entities(
            records, document_title=title or source_uri, gateway=gateway
        )
        entities, relations = build_entity_rows(document.id, entity_records, relation_records)

        settings = get_settings()
        chunks = await _embed_chunks(records, document_id=document.id, settings=settings)

        await chunk_store.replace_for_document(document.id, chunks)
        await figure_store.replace_for_document(document.id, figures)
        await entity_store.replace_for_document(document.id, entities, relations)
        document = await document_store.set_status(
            document.id, status=DocumentStatus.READY, page_count=parsed.page_count
        )
    except EmbeddingFailure:
        logger.error("sync_document: embedding failure for %s, marking FAILED", source_uri)
        await document_store.set_status(document.id, status=DocumentStatus.FAILED)
        raise

    return SyncResult(
        document=document,
        skipped=False,
        chunk_count=len(chunks),
        figure_count=len(figures),
        entity_count=len(entities),
    )


async def prune_documents(keep_source_uris: list[str], *, document_store: DocumentStore) -> int:
    return await document_store.prune_missing(keep_source_uris)
