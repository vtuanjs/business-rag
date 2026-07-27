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
from typing import Sequence

from pydantic import BaseModel, Field

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ingestion.artifacts import ArtifactCache
from ingestion.chunk import ChunkRecord
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from pkg.utils import uuid7
from prompts.loader import load_prompt
from settings import RagSettings, get_settings
from storages.interface import ChunkArtifactStore
from storages.postgres.models import (
    ChunkArtifactKind,
    ChunkEntity,
    Entity,
    EntityRelation,
    SpanKind,
)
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
    artifact_store: ChunkArtifactStore | None = None,
) -> tuple[list[EntityRecord], list[RelationRecord]]:
    """Runs one extraction call per chunk, best-effort (a per-chunk failure
    contributes nothing but never aborts the document, same as
    `ingestion.enrich.enrich_chunks`/`ingestion.figures.extract_figures`).
    Relations reference entities by `(name, type)` — resolved into ids by
    `build_entity_rows` after all chunks have been extracted. Each entity
    records the ordinals of the chunks it came from, so `build_entity_rows`
    can later link it (`ChunkEntity`) to those chunks for graph retrieval.

    What's cached (ADR 0023) is each chunk's *raw* extraction output, before
    any merging — the per-chunk call is the only pure function here. The
    dedup, fuzzy-merge, and admin-alias passes below all run over the whole
    document and stay in play on every ingest, so a cache hit never freezes a
    naming decision that later corpus-wide evidence would have changed."""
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
    cache = ArtifactCache(
        artifact_store,
        kind=ChunkArtifactKind.ENTITIES,
        prompt=DEFAULT_ENTITY_EXTRACTION_PROMPT,
        salt=document_title,
    )
    keys = [cache.key(c.text) for c in chunks]
    cached = await cache.load(keys)

    async def _one(chunk: ChunkRecord, key: str) -> _EntityExtractionOutput | None:
        hit = cached.get(key)
        if hit is not None:
            return _EntityExtractionOutput.model_validate(hit)
        async with semaphore:
            try:
                result = await module.run(
                    _EntityExtractionInput(document_title=document_title, chunk_text=chunk.text)
                )
            except Exception:  # noqa: BLE001 — best-effort, this chunk contributes nothing
                return None
        cache.stage(key, result.model_dump())
        return result

    results = await asyncio.gather(*(_one(c, k) for c, k in zip(chunks, keys)))
    await cache.flush()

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
    # entity id -> the chunk ordinals it was extracted from. Keys include
    # ids of entities reused from another file in the same document (see
    # `existing_entities` below), not just this file's freshly created ones —
    # `link_chunk_entities` needs every id, not just `entities`.
    chunk_ordinals_by_entity_id: dict[str, set[int]]
    # Already-persisted entities (from another file in this document) whose
    # description this file's extraction filled in — the caller persists
    # these via `EntityStore.save_entities`; they're not in `entities`
    # because they must not be re-inserted.
    updated_existing_entities: list[Entity]


def build_entity_rows(
    document_id: str,
    entity_records: list[EntityRecord],
    relation_records: list[RelationRecord],
    *,
    document_file_id: str | None = None,
    existing_entities: Sequence[Entity] = (),
) -> BuiltGraph:
    """Dedupes extracted entities by `(name, type)` (case-insensitive) within
    this document, assigns ids, and resolves each relation's source/target
    against that map — skipping a relation if either side didn't survive
    dedup (shouldn't happen since both come from the same extraction pass,
    but extraction output isn't guaranteed internally consistent).

    `existing_entities` — entities already persisted under this
    `document_id` from a *different* file (a document ingested in parts,
    e.g. "part 1"/"part 2") — is checked first, same-type near-duplicate
    match (`_names_are_near_duplicates`, the same heuristic
    `_merge_near_duplicate_entities` uses within one file's own batch): a
    record matching one is resolved to that entity's existing id instead of
    minting a new row, so ingesting a later part of a multi-file document
    doesn't reintroduce a duplicate this document already has. The caller
    must exclude this file's own (about-to-be-replaced) entities from
    `existing_entities` — matching against a row `replace_for_document_file`
    is about to delete would leave a dangling reference.

    `document_file_id` stamps the originating sub-document onto each newly
    created row (for per-file removal); `document_id` stays the shared
    container scope the knowledge-graph view reads."""
    existing_by_type: dict[str, list[Entity]] = {}
    for existing in existing_entities:
        existing_by_type.setdefault(existing.type.strip().lower(), []).append(existing)

    entities: list[Entity] = []
    updated_existing_entities: list[Entity] = []
    entity_id_by_key: dict[tuple[str, str], str] = {}
    chunk_ordinals_by_entity_id: dict[str, set[int]] = {}
    for record in entity_records:
        key = (record.name.strip().lower(), record.type.strip().lower())
        if key in entity_id_by_key:
            chunk_ordinals_by_entity_id[entity_id_by_key[key]] |= record.chunk_ordinals
            continue

        norm = _normalize_name(record.name)
        matched_existing = next(
            (
                e
                for e in existing_by_type.get(record.type.strip().lower(), [])
                if _names_are_near_duplicates(norm, _normalize_name(e.name))
            ),
            None,
        )
        if matched_existing is not None:
            entity_id_by_key[key] = matched_existing.id
            chunk_ordinals_by_entity_id.setdefault(matched_existing.id, set()).update(
                record.chunk_ordinals
            )
            if matched_existing.description is None and record.description is not None:
                matched_existing.description = record.description
                updated_existing_entities.append(matched_existing)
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
        updated_existing_entities=updated_existing_entities,
    )


def link_chunk_entities(
    graph: BuiltGraph,
    chunk_id_by_ordinal: dict[int, str],
    *,
    document_id: str,
    document_file_id: str | None,
) -> list[ChunkEntity]:
    """Turns the entity→ordinal map into `ChunkEntity` rows, now that the
    chunks have persisted ids. Iterates every id in
    `chunk_ordinals_by_entity_id`, not just `graph.entities` — a chunk can
    link to an entity reused from another file (`build_entity_rows`'s
    `existing_entities`), which isn't a freshly created row. `document_id`/
    `document_file_id` are the file actually being synced (the chunk's
    scope), not necessarily the linked entity's own origin — a reused
    entity's link must be cleaned up when *this* file is resynced/removed,
    not when the entity's original file is. An ordinal with no surviving
    chunk (shouldn't happen — same records produced both) is skipped."""
    links: list[ChunkEntity] = []
    for entity_id, ordinals in graph.chunk_ordinals_by_entity_id.items():
        for ordinal in ordinals:
            chunk_id = chunk_id_by_ordinal.get(ordinal)
            if chunk_id is None:
                continue
            links.append(
                ChunkEntity(
                    chunk_id=chunk_id,
                    entity_id=entity_id,
                    document_id=document_id,
                    document_file_id=document_file_id,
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
