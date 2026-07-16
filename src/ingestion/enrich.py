"""Contextual retrieval (Anthropic's technique): one cheap LLM call per chunk
produces a 1-2 sentence situating header (doc title + section + subject),
prepended only to the *embed* text — stored separately in
`Chunk.context_header` so the UI/prompt shows clean text."""

import asyncio

from pydantic import BaseModel

from ai_gateway import AIGateway
from ingestion.chunk import ChunkRecord
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from prompts.loader import load_prompt
from settings import get_settings
from storages.postgres.models import SpanKind
from task_type import TaskType

DEFAULT_CHUNK_CONTEXT_PROMPT = load_prompt("chunk_context").prompt

_DEFAULT_CONCURRENCY = 8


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
    gateway: AIGateway | None = None,
    concurrency: int = _DEFAULT_CONCURRENCY,
) -> list[ChunkRecord]:
    """Returns a new list of `ChunkRecord`s with `context_header` set. A
    per-chunk failure leaves that chunk's header `None` — best-effort, never
    aborts the whole document (unlike an embedding failure, which
    `ingestion.sync` treats as fatal)."""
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

    async def _one(chunk: ChunkRecord) -> ChunkRecord:
        async with semaphore:
            try:
                result = await module.run(
                    _ContextInput(document_title=document_title, chunk_text=chunk.text)
                )
                chunk.context_header = result.header
            except Exception:  # noqa: BLE001 — best-effort, chunk keeps no header
                pass
        return chunk

    return list(await asyncio.gather(*(_one(c) for c in chunks)))
