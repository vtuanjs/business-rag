"""Contextual retrieval (Anthropic's technique): one cheap LLM call per chunk
produces a 1-2 sentence situating header (doc title + section + subject),
prepended only to the *embed* text — stored separately in
`Chunk.context_header` so the UI/prompt shows clean text.

The header additionally carries the file's `valid_from` as-of date, prefixed
deterministically rather than left to the model: the header is what gets
embedded (`ingestion.sync`), reranked (`retrieval.rerank`), and full-text
indexed (the `chunks.tsv` generated column spans `context_header || text`),
so a date placed here reaches all three retrieval channels for free — and
because the prefix isn't LLM-generated it survives a failed enrich call,
which a date the model was merely asked to mention would not."""

import asyncio
from datetime import date

from pydantic import BaseModel

from ai_gateway import AIGateway
from ingestion.artifacts import ArtifactCache
from ingestion.chunk import ChunkRecord
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from prompts.loader import load_prompt
from settings import get_settings
from storages.interface import ChunkArtifactStore
from storages.postgres.models import ChunkArtifactKind, SpanKind
from task_type import TaskType

DEFAULT_CHUNK_CONTEXT_PROMPT = load_prompt("chunk_context").prompt

_DEFAULT_CONCURRENCY = 8


def as_of_prefix(valid_from: date | None) -> str:
    """The deterministic as-of sentence prepended to a chunk's
    `context_header`. Public so the retrieval/search layer can render the same
    wording and tests can assert on one definition."""
    if valid_from is None:
        return ""
    return f"As of {valid_from.isoformat()}."


def _with_as_of(header: str | None, valid_from: date | None) -> str | None:
    prefix = as_of_prefix(valid_from)
    if not prefix:
        return header
    return f"{prefix} {header}" if header else prefix


class _ContextInput(BaseModel):
    document_title: str
    chunk_text: str


class _ContextOutput(BaseModel):
    header: str


class _ContextualizeModule(BaseModule[_ContextInput, _ContextOutput]):
    output_schema = _ContextOutput

    def render_input(self, data: _ContextInput) -> str:
        return f"Document: {data.document_title}\n\nChunk:\n{data.chunk_text}"


@observe("ingestion.enrich", kind=SpanKind.FLOW_METHOD)
async def enrich_chunks(
    chunks: list[ChunkRecord],
    *,
    document_title: str,
    valid_from: date | None = None,
    gateway: AIGateway | None = None,
    concurrency: int = _DEFAULT_CONCURRENCY,
    artifact_store: ChunkArtifactStore | None = None,
) -> list[ChunkRecord]:
    """Returns a new list of `ChunkRecord`s with `context_header` set. A
    per-chunk failure leaves that chunk's header as just the `valid_from`
    prefix (or `None` when the file has no as-of date) — best-effort, never
    aborts the whole document (unlike an embedding failure, which
    `ingestion.sync` treats as fatal).

    Only the *model-generated* half of the header is cached (ADR 0023): the
    as-of prefix is applied deterministically here, so correcting a file's
    `valid_from` re-embeds every chunk under the new date without paying to
    regenerate a single header."""
    settings = get_settings()
    module = _ContextualizeModule(
        ModuleConfig(
            model_chain=settings.model_chain_for(TaskType.CONTEXTUALIZE),
            system_prompt=DEFAULT_CHUNK_CONTEXT_PROMPT,
            max_tokens=settings.task_max_tokens.get(TaskType.CONTEXTUALIZE),
        ),
        gateway=gateway,
    )
    semaphore = asyncio.Semaphore(concurrency)
    cache = ArtifactCache(
        artifact_store,
        kind=ChunkArtifactKind.CONTEXT,
        prompt=DEFAULT_CHUNK_CONTEXT_PROMPT,
        salt=document_title,
    )
    keys = [cache.key(c.text) for c in chunks]
    cached = await cache.load(keys)

    async def _one(chunk: ChunkRecord, key: str) -> ChunkRecord:
        hit = cached.get(key)
        if hit is not None:
            chunk.context_header = _with_as_of(hit.get("header"), valid_from)
            return chunk
        header: str | None = None
        async with semaphore:
            try:
                result = await module.run(
                    _ContextInput(document_title=document_title, chunk_text=chunk.text)
                )
                header = result.header
                cache.stage(key, {"header": header})
            except Exception:  # noqa: BLE001 — best-effort, chunk keeps the as-of prefix only
                pass
        chunk.context_header = _with_as_of(header, valid_from)
        return chunk

    enriched = list(await asyncio.gather(*(_one(c, k) for c, k in zip(chunks, keys))))
    await cache.flush()
    return enriched
