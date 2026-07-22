"""Lightweight per-document knowledge graph: one LLM call per chunk extracts
named entities and relations between them (GraphRAG-style). Entities are
document-scoped (no cross-document resolution/merging); dedup only happens
within one document's own extraction batch. Because each chunk is extracted
in isolation (no shared context across chunks), the model can't itself keep
naming consistent across a document — the same entity often comes back as
"Postgres" from one chunk and "PostgreSQL" from another. Exact-match dedup
alone would keep both as separate entities, so a fuzzy-merge pass collapses
same-type near-duplicate names before entities are persisted. Each surviving
entity is embedded and linked back to the chunks it was extracted from
(`ChunkEntity`), so the graph is a retrieval channel — a query matches
nearest entities, expands one hop over relations, and resolves to their
source chunks (ADR 0017)."""

import asyncio
from dataclasses import dataclass, field
from difflib import SequenceMatcher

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

# Below this similarity ratio (over normalized, space-stripped names), two
# same-type entities are treated as genuinely different rather than spelling
# variants of one thing. Tuned to catch "Postgres"/"PostgresSQL"/"PostgreSQL"
# (ratios ~0.84-0.95) while leaving unrelated same-type entities like
# "America"/"Bank of America" apart (ratio ~0.7).
_FUZZY_NAME_MATCH_THRESHOLD = 0.8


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


def _normalize_name(name: str) -> str:
    return "".join(ch for ch in name.strip().lower() if ch.isalnum())


def _names_are_near_duplicates(a: str, b: str) -> bool:
    if a == b:
        return True
    return SequenceMatcher(None, a, b).ratio() >= _FUZZY_NAME_MATCH_THRESHOLD


def _merge_near_duplicate_entities(
    records_by_key: dict[tuple[str, str], EntityRecord],
) -> tuple[list[EntityRecord], dict[tuple[str, str], EntityRecord]]:
    """Collapses same-type entities whose extracted names are near-duplicates
    into one record each, keeping the most frequently mentioned spelling as
    canonical (tie-broken by longer name). Returns the merged records plus a
    map from each original `(name, type)` key to the canonical record it was
    folded into, so relations extracted under a pre-merge name can be
    resolved afterwards."""
    by_type: dict[str, list[tuple[tuple[str, str], EntityRecord]]] = {}
    for key, record in records_by_key.items():
        by_type.setdefault(key[1], []).append((key, record))

    merged: list[EntityRecord] = []
    alias_map: dict[tuple[str, str], EntityRecord] = {}
    for group in by_type.values():
        clusters: list[EntityRecord] = []
        for key, record in group:
            norm = _normalize_name(record.name)
            canonical = next(
                (c for c in clusters if _names_are_near_duplicates(norm, _normalize_name(c.name))),
                None,
            )
            if canonical is None:
                clusters.append(record)
                alias_map[key] = record
                continue
            more_mentions = len(record.chunk_ordinals) > len(canonical.chunk_ordinals)
            same_mentions = len(record.chunk_ordinals) == len(canonical.chunk_ordinals)
            if more_mentions or (same_mentions and len(record.name) > len(canonical.name)):
                canonical.name = record.name
            canonical.chunk_ordinals |= record.chunk_ordinals
            if not canonical.description and record.description:
                canonical.description = record.description
            alias_map[key] = canonical
        merged.extend(clusters)

    return merged, alias_map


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

    merged_records, alias_map = _merge_near_duplicate_entities(records_by_key)
    for relation in relation_records:
        source = alias_map.get(
            (relation.source.strip().lower(), relation.source_type.strip().lower())
        )
        if source is not None:
            relation.source, relation.source_type = source.name, source.type
        target = alias_map.get(
            (relation.target.strip().lower(), relation.target_type.strip().lower())
        )
        if target is not None:
            relation.target, relation.target_type = target.name, target.type

    return merged_records, relation_records


def apply_admin_aliases(
    entity_records: list[EntityRecord],
    relation_records: list[RelationRecord],
    alias_map: dict[tuple[str, str], tuple[str, str]],
) -> tuple[list[EntityRecord], list[RelationRecord]]:
    """Rewrites extracted entities/relations through an admin-curated naming
    correction (`storages.postgres.EntityAlias`, looked up by
    `ingestion.sync` before persisting) — an authoritative override on top of
    the algorithmic fuzzy-merge above, so a spelling variant an admin has
    already resolved (e.g. via `/admin/entity-aliases`) converges on the
    canonical name from the moment it's extracted, rather than relying on
    `_merge_near_duplicate_entities`'s similarity heuristic to catch it again.
    Two records whose keys resolve to the same canonical `(name, type)` (e.g.
    "Postgres" and "pg" both aliased to "PostgreSQL") are merged the same way
    `_merge_near_duplicate_entities` merges algorithmic near-duplicates."""
    if not alias_map:
        return entity_records, relation_records

    merged: dict[tuple[str, str], EntityRecord] = {}
    remap: dict[tuple[str, str], EntityRecord] = {}
    for record in entity_records:
        key = (record.name.strip().lower(), record.type.strip().lower())
        canonical_name, canonical_type = alias_map.get(key, (record.name, record.type))
        canonical_key = (canonical_name.strip().lower(), canonical_type.strip().lower())
        existing = merged.get(canonical_key)
        if existing is None:
            record.name, record.type = canonical_name, canonical_type
            merged[canonical_key] = record
        else:
            existing.chunk_ordinals |= record.chunk_ordinals
            if not existing.description and record.description:
                existing.description = record.description
        remap[key] = merged[canonical_key]

    for relation in relation_records:
        source = remap.get((relation.source.strip().lower(), relation.source_type.strip().lower()))
        if source is not None:
            relation.source, relation.source_type = source.name, source.type
        target = remap.get((relation.target.strip().lower(), relation.target_type.strip().lower()))
        if target is not None:
            relation.target, relation.target_type = target.name, target.type

    return list(merged.values()), relation_records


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
                text, model=settings.rag_embedding_model, is_query=False
            )
        except Exception:  # noqa: BLE001 — best-effort, this entity stays unsearchable
            entity.embedding = None
