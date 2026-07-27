"""Document expansion (Doc2Query): one cheap LLM call per chunk generates the
questions a user might ask that the chunk answers, plus synonyms/abbreviations,
and folds them into the chunk's `expansion` field.

Unlike `ingestion.enrich`'s situating header, this text targets *lexical and
semantic recall*: academic or terse source prose often shares no words with how
a real user phrases the same question, so the chunk is embedded and full-text
indexed together with the predicted queries (`ingestion.sync` concatenates
`context_header + expansion + text` into the embed input, and the `chunks.tsv`
generated column spans `context_header || expansion || text`). It is
deliberately kept out of the reranker input and the text shown to the
user/judge — those still see only the clean `context_header + text`, so the
synthetic queries widen *what is found* without polluting *how it is scored* or
displayed.

Best-effort, exactly like `enrich`/`figures`/`entities`: a per-chunk failure
leaves `expansion=None` (that chunk simply isn't expanded) and never aborts the
document — only a chunk *embedding* failure is fatal (`ingestion.sync`)."""

import asyncio

from pydantic import BaseModel, Field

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

DEFAULT_DOC_EXPANSION_PROMPT = load_prompt("doc_expansion").prompt

_DEFAULT_CONCURRENCY = 8


class _ExpandInput(BaseModel):
    document_title: str
    chunk_text: str


class _ExpandOutput(BaseModel):
    questions: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)


class _ExpansionModule(BaseModule[_ExpandInput, _ExpandOutput]):
    output_schema = _ExpandOutput

    def render_input(self, data: _ExpandInput) -> str:
        return f"Document: {data.document_title}\n\nChunk:\n{data.chunk_text}"


def format_expansion(
    questions: list[str], synonyms: list[str], *, max_questions: int
) -> str | None:
    """Join the generated questions (capped at `max_questions`) and synonyms
    into the single string stored on `ChunkRecord.expansion`. Returns `None`
    when nothing usable was produced, so an empty expansion is indistinguishable
    from a skipped/failed one downstream (both leave the embed text unchanged).
    Public so `ingestion.sync` and tests share one definition of the shape."""
    parts = [q.strip() for q in questions[:max_questions] if q.strip()]
    parts.extend(s.strip() for s in synonyms if s.strip())
    if not parts:
        return None
    return " ".join(parts)


@observe("ingestion.expand", kind=SpanKind.FLOW_METHOD)
async def expand_chunks(
    chunks: list[ChunkRecord],
    *,
    document_title: str,
    gateway: AIGateway | None = None,
    concurrency: int = _DEFAULT_CONCURRENCY,
    artifact_store: ChunkArtifactStore | None = None,
) -> list[ChunkRecord]:
    """Returns a new list of `ChunkRecord`s with `expansion` set (or left
    `None` on a per-chunk failure). Mutates and returns the same records, like
    `enrich_chunks`.

    The cached payload is the model's raw questions/synonyms rather than the
    joined string, which is why `doc_expansion_max_questions` is deliberately
    absent from the cache key: retuning the cap re-slices the artifacts
    already stored instead of paying to regenerate every one of them."""
    settings = get_settings()
    max_questions = settings.doc_expansion_max_questions
    module = _ExpansionModule(
        ModuleConfig(
            model_chain=settings.model_chain_for(TaskType.DOC_EXPANSION),
            system_prompt=DEFAULT_DOC_EXPANSION_PROMPT,
            max_tokens=settings.task_max_tokens.get(TaskType.DOC_EXPANSION),
        ),
        gateway=gateway,
    )
    semaphore = asyncio.Semaphore(concurrency)
    cache = ArtifactCache(
        artifact_store,
        kind=ChunkArtifactKind.EXPANSION,
        prompt=DEFAULT_DOC_EXPANSION_PROMPT,
        salt=document_title,
    )
    keys = [cache.key(c.text) for c in chunks]
    cached = await cache.load(keys)

    async def _one(chunk: ChunkRecord, key: str) -> ChunkRecord:
        hit = cached.get(key)
        if hit is not None:
            chunk.expansion = format_expansion(
                hit.get("questions") or [], hit.get("synonyms") or [], max_questions=max_questions
            )
            return chunk
        async with semaphore:
            try:
                result = await module.run(
                    _ExpandInput(document_title=document_title, chunk_text=chunk.text)
                )
                chunk.expansion = format_expansion(
                    result.questions, result.synonyms, max_questions=max_questions
                )
                cache.stage(key, {"questions": result.questions, "synonyms": result.synonyms})
            except Exception:  # noqa: BLE001 — best-effort, chunk stays unexpanded
                chunk.expansion = None
        return chunk

    expanded = list(await asyncio.gather(*(_one(c, k) for c, k in zip(chunks, keys))))
    await cache.flush()
    return expanded
