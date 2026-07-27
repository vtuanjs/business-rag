"""The core per-file sync loop, with change detection at two granularities.

**File level:** a sha256 `content_hash` (over `parsed.markdown()` plus the
file's `valid_from` as-of date, not raw bytes) — unchanged hash = skip
entirely (zero embed calls); changed = update the `document_files` row +
replace that file's child `chunks`/`figures`/`entities` via the
`replace_for_document_file` methods (scoped to one file, so a sibling file in
the same `Document` container is never touched), then roll the container
`Document.status` up from its files.

**Chunk level:** that hash is all-or-nothing, so on its own it makes a
one-paragraph correction cost exactly as much as a fresh upload — every chunk
re-enriched, re-expanded, re-extracted. The `chunk_artifact_store` threaded
into the passes below is the finer answer (ADR 0023): each pass's output is
content-addressed, so only genuinely-changed chunks pay for a model call.
Chunk *rows* are still rewritten wholesale (boundaries can shift anywhere in
a file, and `tsv` is a generated column — see ADR 0019); it's the expensive
derivation, not the persistence, that's made incremental.

Deliberately diverges from the tool/example catalog's best-effort embedding:
any embedding failure marks the file `FAILED` and re-raises — a systemic
embedding failure must abort loudly, not persist a null vector and silently
degrade retrieval quality for the whole file."""

import hashlib
import logging
from dataclasses import dataclass
from datetime import date
from typing import Awaitable, Callable

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ingestion.chunk import ChunkRecord, chunk_document
from ingestion.entities import (
    apply_admin_aliases,
    build_entity_rows,
    embed_entities,
    extract_entities,
    link_chunk_entities,
)
from ingestion.enrich import enrich_chunks
from ingestion.expand import expand_chunks
from ingestion.figures import extract_figures
from ingestion.parse import ParsedDocument, parse_document
from ingestion.status import aggregate_document_status
from observability.otel import observe
from settings import RagSettings, get_settings
from storages.interface import (
    ChunkArtifactStore,
    ChunkStore,
    DocumentFileStore,
    DocumentStore,
    EntityStore,
    FigureStore,
    ObjectStore,
)
from storages.postgres.models import Chunk, DocumentFile, DocumentStatus, Figure, SpanKind

logger = logging.getLogger(__name__)


class EmbeddingFailure(RuntimeError):
    """Raised when a chunk's embedding call returns `None` (model
    unavailable) or raises — wrapped so `sync_document_file` can catch one
    exception type regardless of which failure mode occurred."""


@dataclass
class SyncResult:
    document_file: DocumentFile
    skipped: bool
    chunk_count: int
    figure_count: int
    entity_count: int


def _content_hash(markdown: str, valid_from: date | None) -> str:
    """Covers the as-of date as well as the parsed text: `valid_from` is
    prefixed onto every chunk's `context_header` (`ingestion.enrich`) and so
    is part of what gets embedded. Hashing the markdown alone would let an
    edited as-of date collide with the stored hash, skip the sync entirely,
    and leave every chunk embedding the previous date with no way to fix it
    short of re-uploading the file."""
    payload = f"{markdown}\n\x00as_of:{valid_from.isoformat() if valid_from else ''}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def recompute_document_status(
    document_id: str,
    *,
    document_store: DocumentStore,
    document_file_store: DocumentFileStore,
) -> None:
    """Reads every file's status for the container and writes the rolled-up
    aggregate onto the `Document`. Called after each file finishes so a
    document reads READY only once all its files are READY (and FAILED the
    moment any file fails)."""
    files = await document_file_store.list_for_document(document_id)
    status = aggregate_document_status(f.status for f in files)
    await document_store.set_status(document_id, status=status)


@observe("ingestion.embed", kind=SpanKind.FLOW_METHOD)
async def _embed_chunks(
    records: list[ChunkRecord],
    *,
    document_id: str,
    document_file_id: str,
    settings: RagSettings,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for record in records:
        # Doc2Query text (record.expansion) is folded into the *embedded* text
        # here and into the `tsv` generated column in Postgres — the same
        # `context_header || expansion || text` order in both, so dense and
        # sparse are indexed over identical text. The reranker and the
        # user-visible chunk still use only `context_header + text`.
        embed_parts = [
            part for part in (record.context_header, record.expansion, record.text) if part
        ]
        embed_text_input = "\n\n".join(embed_parts)
        try:
            embedding = await embed_text(
                embed_text_input,
                model=settings.rag_embedding_model,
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
                document_file_id=document_file_id,
                ordinal=record.ordinal,
                text=record.text,
                context_header=record.context_header,
                expansion=record.expansion,
                embedding=embedding,
                page_no=record.page_no,
                section_path=record.section_path,
                figure_key=record.figure_key,
            )
        )
    return chunks


@observe("ingestion.sync_document_file", kind=SpanKind.INGESTION)
async def sync_document_file(
    *,
    document_file: DocumentFile,
    document_store: DocumentStore,
    document_file_store: DocumentFileStore,
    chunk_store: ChunkStore,
    figure_store: FigureStore,
    entity_store: EntityStore,
    object_store: ObjectStore,
    chunk_artifact_store: ChunkArtifactStore | None = None,
    gateway: AIGateway | None = None,
    parse_path: str | None = None,
    parse: Callable[[str], ParsedDocument] = parse_document,
    chunk: Callable[[ParsedDocument], list[ChunkRecord]] = chunk_document,
    enrich: Callable[..., Awaitable[list[ChunkRecord]]] = enrich_chunks,
    expand: Callable[..., Awaitable[list[ChunkRecord]]] = expand_chunks,
    process_figures: Callable[..., Awaitable[list[Figure]]] = extract_figures,
    process_entities: Callable[..., Awaitable[tuple[list, list]]] = extract_entities,
) -> SyncResult:
    """Parses, chunks, enriches, embeds, and persists one file (sub-document)
    of a `Document` container. Every stage is an injectable callable
    (defaults to the real Docling-backed implementations) so this can be
    exercised offline in tests. Raises `EmbeddingFailure` (after marking the
    file `FAILED`) if any chunk fails to embed.

    `document_file.source_uri` is the persistent reference stored on the row
    (e.g. a `/files/<key>` upload path) — not necessarily something Docling
    can open directly. `parse_path`, when given, is what's actually handed to
    `parse` instead (e.g. a local temp file the caller hydrated an uploaded
    object's bytes into); defaults to `source_uri` for callers (like
    `ingestion.cli`) where the two are the same thing."""
    source_uri = document_file.source_uri
    title = document_file.title
    parsed = parse(parse_path or source_uri)
    markdown = parsed.markdown()
    content_hash = _content_hash(markdown, document_file.valid_from)

    if document_file.content_hash == content_hash and document_file.status == DocumentStatus.READY:
        return SyncResult(
            document_file=document_file,
            skipped=True,
            chunk_count=0,
            figure_count=0,
            entity_count=0,
        )

    document_id = document_file.document_id
    document_file = await document_file_store.set_status(
        document_file.id, status=DocumentStatus.PROCESSING
    )
    await recompute_document_status(
        document_id, document_store=document_store, document_file_store=document_file_store
    )

    try:
        settings = get_settings()
        # Chunk-level reuse of the LLM passes below (ADR 0023): the file-level
        # `content_hash` above only answers "did anything change", so without
        # this a one-paragraph correction re-derives every chunk in the file.
        artifact_store = chunk_artifact_store if settings.ingestion_artifact_cache_enabled else None
        records = chunk(parsed)
        records = await enrich(
            records,
            document_title=title or source_uri,
            valid_from=document_file.valid_from,
            gateway=gateway,
            artifact_store=artifact_store,
        )
        # Doc2Query expansion (best-effort, gated) — folds predicted questions +
        # synonyms into each chunk's `expansion`, picked up by `_embed_chunks`
        # and the `tsv` generated column. Runs after enrich so it operates on
        # the same records; a failed chunk just stays unexpanded.
        if settings.doc_expansion_enabled:
            records = await expand(
                records,
                document_title=title or source_uri,
                gateway=gateway,
                artifact_store=artifact_store,
            )
        figures = await process_figures(
            parsed,
            records,
            document_id=document_id,
            document_file_id=document_file.id,
            object_store=object_store,
            gateway=gateway,
            artifact_store=artifact_store,
        )
        entity_records, relation_records = await process_entities(
            records,
            document_title=title or source_uri,
            gateway=gateway,
            artifact_store=artifact_store,
        )
        # Admin-curated naming corrections (`/admin/entity-aliases`) take
        # priority over the algorithmic fuzzy-merge inside `process_entities`
        # — applied here, not baked into extraction, so a correction made
        # after this document was first ingested still takes effect on the
        # next re-sync.
        alias_map = await entity_store.alias_map([(r.name, r.type) for r in entity_records])
        entity_records, relation_records = apply_admin_aliases(
            entity_records, relation_records, alias_map
        )
        # A document ingested in parts (e.g. "part 1"/"part 2") already has
        # entities persisted under other files in this document — match
        # against those too, so this file's extraction reuses "PostgreSQL"
        # from part 1 instead of minting a second entity for it. Excludes
        # this file's own (about-to-be-replaced) rows — matching a row
        # `replace_for_document_file` is about to delete would dangle.
        other_file_entities, _ = await entity_store.get_graph_for_document(document_id)
        other_file_entities = [
            e for e in other_file_entities if e.document_file_id != document_file.id
        ]
        graph = build_entity_rows(
            document_id,
            entity_records,
            relation_records,
            document_file_id=document_file.id,
            existing_entities=other_file_entities,
        )
        # Best-effort — a failed entity embedding leaves that node unsearchable
        # but never aborts the file (unlike chunk embedding below).
        await embed_entities(graph.entities + graph.updated_existing_entities, settings=settings)

        chunks = await _embed_chunks(
            records,
            document_id=document_id,
            document_file_id=document_file.id,
            settings=settings,
        )
        chunk_entities = link_chunk_entities(
            graph,
            {c.ordinal: c.id for c in chunks},
            document_id=document_id,
            document_file_id=document_file.id,
        )

        await chunk_store.replace_for_document_file(document_file.id, chunks)
        await figure_store.replace_for_document_file(document_file.id, figures)
        await entity_store.replace_for_document_file(
            document_file.id, graph.entities, graph.relations, chunk_entities
        )
        if graph.updated_existing_entities:
            await entity_store.save_entities(graph.updated_existing_entities)
        document_file = await document_file_store.set_status(
            document_file.id,
            status=DocumentStatus.READY,
            content_hash=content_hash,
            page_count=parsed.page_count,
        )
    except EmbeddingFailure:
        logger.error("sync_document_file: embedding failure for %s, marking FAILED", source_uri)
        await document_file_store.set_status(document_file.id, status=DocumentStatus.FAILED)
        await recompute_document_status(
            document_id, document_store=document_store, document_file_store=document_file_store
        )
        raise

    await recompute_document_status(
        document_id, document_store=document_store, document_file_store=document_file_store
    )

    return SyncResult(
        document_file=document_file,
        skipped=False,
        chunk_count=len(chunks),
        figure_count=len(figures),
        entity_count=len(graph.entities),
    )
