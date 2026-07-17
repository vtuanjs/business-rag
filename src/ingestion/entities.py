"""Lightweight per-document knowledge graph: one LLM call per chunk extracts
named entities and relations between them (GraphRAG-style). Entities are
document-scoped (no cross-document resolution/merging); dedup only happens
within one document's own extraction batch. Each entity is embedded and
linked back to the chunks it was extracted from (`ChunkEntity`), so the graph
is a retrieval channel — a query matches nearest entities, expands one hop
over relations, and resolves to their source chunks (ADR 0017)."""

import asyncio
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ingestion.chunk import ChunkRecord
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from pkg.utils import uuid7
from prompts.loader import load_prompt
from settings import RagSettings, get_settings
from storages.postgres.models import ChunkEntity, Entity, EntityRelation, SpanKind
from task_type import TaskType

DEFAULT_ENTITY_EXTRACTION_PROMPT = load_prompt("entity_extraction").prompt

_DEFAULT_CONCURRENCY = 8


@dataclass
class EntityRecord:
    name: str
    type: str
    description: str | None = None
    # Ordinals of the chunks this entity was extracted from — resolved into
    # `ChunkEntity` links (chunk id ↔ entity id) by the ingestion pass once
    # the chunks have been persisted with ids.
    chunk_ordinals: set[int] = field(default_factory=set)


@dataclass
class RelationRecord:
    source: str
    source_type: str
    target: str
    target_type: str
    relation: str
    description: str | None = None


class _EntityExtractionInput(BaseModel):
    document_title: str
    chunk_text: str


class _ExtractedEntity(BaseModel):
    name: str
    type: str
    description: str | None = None


class _ExtractedRelation(BaseModel):
    source: str
    target: str
    relation: str
    description: str | None = None


class _EntityExtractionOutput(BaseModel):
    entities: list[_ExtractedEntity] = Field(default_factory=list)
    relations: list[_ExtractedRelation] = Field(default_factory=list)


class _EntityExtractionModule(BaseModule[_EntityExtractionInput, _EntityExtractionOutput]):
    output_schema = _EntityExtractionOutput

    def render_input(self, data: _EntityExtractionInput) -> str:
        return f"Document: {data.document_title}\n\nChunk:\n{data.chunk_text}"


@observe("ingestion.entities", kind=SpanKind.FLOW_METHOD)
async def extract_entities(
    chunks: list[ChunkRecord],
    *,
    document_title: str,
    gateway: AIGateway | None = None,
    concurrency: int = _DEFAULT_CONCURRENCY,
) -> tuple[list[EntityRecord], list[RelationRecord]]:
    """Runs one extraction call per chunk, best-effort (a per-chunk failure
    contributes nothing but never aborts the document, same as
    `ingestion.enrich.enrich_chunks`/`ingestion.figures.extract_figures`).
    Relations reference entities by `(name, type)` — resolved into ids by
    `build_entity_rows` after all chunks have been extracted. Each entity
    records the ordinals of the chunks it came from, so `build_entity_rows`
    can later link it (`ChunkEntity`) to those chunks for graph retrieval."""
    settings = get_settings()
    module = _EntityExtractionModule(
        ModuleConfig(
            model_chain=settings.model_chain_for(TaskType.ENTITY_EXTRACTION),
            system_prompt=DEFAULT_ENTITY_EXTRACTION_PROMPT,
            max_tokens=settings.task_max_tokens.get(TaskType.ENTITY_EXTRACTION),
        ),
        gateway=gateway,
    )
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(chunk: ChunkRecord) -> _EntityExtractionOutput | None:
        async with semaphore:
            try:
                return await module.run(
                    _EntityExtractionInput(document_title=document_title, chunk_text=chunk.text)
                )
            except Exception:  # noqa: BLE001 — best-effort, this chunk contributes nothing
                return None

    results = await asyncio.gather(*(_one(c) for c in chunks))

    # Merge per-chunk extractions into one record per (name, type), unioning
    # the chunk ordinals each occurrence came from.
    records_by_key: dict[tuple[str, str], EntityRecord] = {}
    relation_records: list[RelationRecord] = []
    entity_types_by_name: dict[str, str] = {}
    for chunk, result in zip(chunks, results):
        if result is None:
            continue
        for entity in result.entities:
            key = (entity.name.strip().lower(), entity.type.strip().lower())
            record = records_by_key.get(key)
            if record is None:
                record = EntityRecord(
                    name=entity.name, type=entity.type, description=entity.description
                )
                records_by_key[key] = record
            record.chunk_ordinals.add(chunk.ordinal)
            entity_types_by_name.setdefault(entity.name, entity.type)
        for relation in result.relations:
            source_type = entity_types_by_name.get(relation.source)
            target_type = entity_types_by_name.get(relation.target)
            if source_type is None or target_type is None:
                continue  # relation references an entity not extracted from this chunk batch
            relation_records.append(
                RelationRecord(
                    source=relation.source,
                    source_type=source_type,
                    target=relation.target,
                    target_type=target_type,
                    relation=relation.relation,
                    description=relation.description,
                )
            )

    return list(records_by_key.values()), relation_records


@dataclass
class BuiltGraph:
    """The persistable knowledge graph for one file: entity/relation rows plus
    the ordinal-keyed link from each entity to the chunks it was extracted
    from — resolved into `ChunkEntity` rows by `link_chunk_entities` once the
    chunks have ids."""

    entities: list[Entity]
    relations: list[EntityRelation]
    # entity id -> the chunk ordinals it was extracted from.
    chunk_ordinals_by_entity_id: dict[str, set[int]]


def build_entity_rows(
    document_id: str,
    entity_records: list[EntityRecord],
    relation_records: list[RelationRecord],
    *,
    document_file_id: str | None = None,
) -> BuiltGraph:
    """Dedupes extracted entities by `(name, type)` (case-insensitive) within
    this document, assigns ids, and resolves each relation's source/target
    against that map — skipping a relation if either side didn't survive
    dedup (shouldn't happen since both come from the same extraction pass,
    but extraction output isn't guaranteed internally consistent).

    `document_file_id` stamps the originating sub-document onto each row (for
    per-file removal); `document_id` stays the shared container scope the
    knowledge-graph view reads."""
    entities: list[Entity] = []
    entity_id_by_key: dict[tuple[str, str], str] = {}
    chunk_ordinals_by_entity_id: dict[str, set[int]] = {}
    for record in entity_records:
        key = (record.name.strip().lower(), record.type.strip().lower())
        if key in entity_id_by_key:
            chunk_ordinals_by_entity_id[entity_id_by_key[key]] |= record.chunk_ordinals
            continue
        entity = Entity(
            id=uuid7(),
            document_id=document_id,
            document_file_id=document_file_id,
            name=record.name,
            type=record.type,
            description=record.description,
        )
        entities.append(entity)
        entity_id_by_key[key] = entity.id
        chunk_ordinals_by_entity_id[entity.id] = set(record.chunk_ordinals)

    relations: list[EntityRelation] = []
    for record in relation_records:
        source_id = entity_id_by_key.get(
            (record.source.strip().lower(), record.source_type.strip().lower())
        )
        target_id = entity_id_by_key.get(
            (record.target.strip().lower(), record.target_type.strip().lower())
        )
        if source_id is None or target_id is None:
            continue
        relations.append(
            EntityRelation(
                id=uuid7(),
                document_id=document_id,
                document_file_id=document_file_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relation=record.relation,
                description=record.description,
            )
        )

    return BuiltGraph(
        entities=entities,
        relations=relations,
        chunk_ordinals_by_entity_id=chunk_ordinals_by_entity_id,
    )


def link_chunk_entities(
    graph: BuiltGraph, chunk_id_by_ordinal: dict[int, str]
) -> list[ChunkEntity]:
    """Turns the entity→ordinal map into `ChunkEntity` rows, now that the
    chunks have persisted ids. An ordinal with no surviving chunk (shouldn't
    happen — same records produced both) is skipped."""
    links: list[ChunkEntity] = []
    for entity in graph.entities:
        for ordinal in graph.chunk_ordinals_by_entity_id.get(entity.id, set()):
            chunk_id = chunk_id_by_ordinal.get(ordinal)
            if chunk_id is None:
                continue
            links.append(
                ChunkEntity(
                    chunk_id=chunk_id,
                    entity_id=entity.id,
                    document_id=entity.document_id,
                    document_file_id=entity.document_file_id,
                )
            )
    return links


async def embed_entities(entities: list[Entity], *, settings: RagSettings) -> None:
    """Embeds each entity's `name` (+ `description`) in place, best-effort:
    a failed/unavailable embedding leaves `embedding=None` (the entity simply
    won't be reachable by graph search), never raising — unlike chunk
    embedding, which must abort the file loudly. Same asymmetric RAG space as
    chunks, indexed as document content (`is_query=False`)."""
    for entity in entities:
        text = entity.name if not entity.description else f"{entity.name}: {entity.description}"
        try:
            entity.embedding = await embed_text(
                text, model_chain=settings.rag_embedding_model_chain, is_query=False
            )
        except Exception:  # noqa: BLE001 — best-effort, this entity stays unsearchable
            entity.embedding = None
