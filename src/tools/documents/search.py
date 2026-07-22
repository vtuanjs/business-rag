"""`search_documents` — the core RAG capability: dense+sparse hybrid search
over ingested business documents, RRF-fused and reranked. Assembled here,
the single place `tools/__init__.py` imports unconditionally.
"""

import json
from contextvars import ContextVar
from datetime import date

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from observability.otel import (
    observe,
    score_current_trace,
    span,
    tracing_enabled,
    update_current_observation,
    update_current_span,
)
from modules.base import ModuleConfig
from modules.query_expansion import (
    DEFAULT_QUERY_EXPANSION_PROMPT,
    QueryExpansionInput,
    QueryExpansionModule,
)
from pkg.utils import wrap_untrusted_data
from retrieval.fuse import FusedResult
from retrieval.pipeline import retrieve_chunks
from settings import RagSettings, get_settings
from storages.postgres.models import SpanKind
from storages.providers import (
    get_chunk_store,
    get_document_file_store,
    get_document_store,
    get_entity_store,
)
from task_type import TaskType

# The calling turn's ACL principals — `(principal_type, principal_id)` tuples
# matching `ChunkStore.dense_search`/`sparse_search`'s `principal_ids` param.
# Set by `agents.flows.rag_flow.RagFlow.chat_reply` before running the tool
# loop (same contextvar-over-explicit-threading shape as `observability.otel`'s
# `_current_session_id`, since this `StructuredTool` is a module-level
# singleton whose `args_schema` the model controls — there's no per-call
# channel for caller-supplied context to ride along on). `None` (the
# default) means unscoped/internal — every document visible, no ACL join.
principal_ids_var: ContextVar[list[tuple[str, str]] | None] = ContextVar(
    "search_documents_principal_ids", default=None
)

# Document ids to scope this turn's retrieval to (web's "Document" header
# dropdown) — same contextvar-over-explicit-threading shape as
# `principal_ids_var`, set alongside it by `RagFlow.chat_reply`. `None` (the
# default) means unscoped: every document `principal_ids` allows.
document_ids_var: ContextVar[list[str] | None] = ContextVar(
    "search_documents_document_ids", default=None
)

# Recent conversation turns, rendered as plain text — same contextvar-over-
# explicit-threading shape as `principal_ids_var`/`document_ids_var`, set
# alongside them by `RagFlow.chat_reply`. Threaded into query expansion/HyDE
# (`_expand_query`) so an ambiguous tool-call query (the calling model's own
# rewrite, imperfect on a multi-hop follow-up) can still be disambiguated
# against what was actually said, rather than expanded/HyDE'd as-is. `None`
# (the default, e.g. `just ingest`'s CLI path or a direct module call) means
# no history available — `_expand_query` degrades to query-only, its
# pre-existing behavior.
history_context_var: ContextVar[str | None] = ContextVar(
    "search_documents_history_context", default=None
)

_NAME = "search_documents"
_DESCRIPTION = (
    "Search the ingested business knowledge base (documents, reports, policies) for "
    "passages relevant to a question. Always call this before answering a question that "
    "could be grounded in the knowledge base. Never call it for greetings, thanks, or "
    "chit-chat unrelated to the knowledge base. Returns numbered, citable passages."
)

_RETRIEVAL_CONFIDENCE_SCORE = "retrieval_confidence"
_RETRIEVAL_LOW_CONFIDENCE_SCORE = "retrieval_low_confidence"

# Prefixed to the search result the model sees when the top reranked score is
# below `RagSettings.retrieval_min_confidence` — nudges the model to hedge or
# abstain instead of confidently answering from a weak match. Never drops the
# passages themselves, so it degrades gracefully if the threshold is mis-set.
_LOW_CONFIDENCE_NOTE = (
    "[low confidence] The best match below scored under the configured relevance "
    "threshold. If these passages do not clearly and directly answer the question, tell "
    "the user you don't have enough information in the knowledge base rather than guessing."
)


class _SearchQuery(BaseModel):
    query: str = Field(
        description=(
            "A natural-language search query over the knowledge base. Must be "
            "self-contained: resolve any pronoun or reference back to the conversation "
            "(e.g. rewrite 'what about last year?' following a question about 2024 revenue "
            "into 'revenue in 2023'), since this query is embedded and searched on its own, "
            "with no other conversation context attached. A bare confirmation reply ('có', "
            "'yes', 'sure') to something you just offered must be rewritten into the topic "
            "you offered, not the confirmation word itself (e.g. after offering more detail "
            "on 'quantization trade-offs in LoRA/QLoRA', a 'có' reply becomes the query "
            "'quantization trade-offs in LoRA/QLoRA', never 'có')."
        )
    )


async def _document_titles(reranked: list[FusedResult]) -> dict[str, str]:
    """Titles for the documents behind `reranked`'s chunks — looked up once
    so both the model-facing citation text and the trace metadata can name
    the source document, not just its page/section."""
    document_ids = {r.chunk.document_id for r in reranked}
    if not document_ids:
        return {}
    # Sequential over one session, not `asyncio.gather`: concurrent `.get()`s on
    # a single `AsyncSession` race on its one connection and raise ("concurrent
    # operations are not permitted") — which, swallowed by the caller, would
    # silently drop every citation title. These are cheap PK lookups.
    async with get_document_store() as document_store:
        documents = [await document_store.get(doc_id) for doc_id in document_ids]
    return {doc.id: doc.title for doc in documents if doc is not None and doc.title}


async def _as_of_dates(reranked: list[FusedResult]) -> dict[str, date]:
    """`valid_from` per `document_file_id` for the retrieved chunks, so each
    citation can be dated. Keyed by file rather than document because sibling
    files in one container can carry different as-of dates. Chunks predating
    the multi-file split have no `document_file_id` and are simply undated."""
    file_ids = {r.chunk.document_file_id for r in reranked if r.chunk.document_file_id}
    if not file_ids:
        return {}
    # Sequential over one session (see `_document_titles`): concurrent `.get()`s
    # on one `AsyncSession` would race on its single connection and, swallowed,
    # silently drop every citation date.
    async with get_document_file_store() as document_file_store:
        files = [await document_file_store.get(fid) for fid in file_ids]
    return {f.id: f.valid_from for f in files if f is not None and f.valid_from is not None}


def _format_results(
    results: list[FusedResult],
    titles: dict[str, str],
    as_of: dict[str, date],
) -> str:
    if not results:
        return "No relevant documents found."
    lines = []
    for i, fused in enumerate(results, start=1):
        chunk = fused.chunk
        title = titles.get(chunk.document_id, "")
        location = f"p.{chunk.page_no}" if chunk.page_no is not None else ""
        section = chunk.section_path or ""
        figure = f" (figure: {chunk.figure_key})" if chunk.figure_key else ""
        dated = as_of.get(chunk.document_file_id or "")
        # The as-of date is already inside the embedded text via
        # `context_header`, but that's never shown to the model — repeat it
        # here so the model can date its answer and prefer newer sources.
        when = f"as of {dated.isoformat()}" if dated else ""
        header = ", ".join(part for part in (title, location, section, when) if part)
        lines.append(f"[{i}] {header}{figure}\n{chunk.text}")
    return "\n\n".join(lines)


@observe(name="query_expansion", kind=SpanKind.FLOW_METHOD)
async def _expand_query(query: str, settings: RagSettings) -> list[str]:
    """Query transformation (Feature: query rewriting + HyDE). Returns the
    *extra* query strings to dense-search alongside the original — alternate
    phrasings/sub-queries plus a hypothetical answer passage — or `[]` when
    disabled or the (best-effort) expansion call fails. Never raises: a bad
    expansion must not sink the search."""
    if not settings.query_expansion_enabled:
        return []
    try:
        module = QueryExpansionModule(
            ModuleConfig(
                model_chain=settings.model_chain_for(TaskType.QUERY_EXPANSION),
                system_prompt=DEFAULT_QUERY_EXPANSION_PROMPT,
                max_tokens=settings.task_max_tokens.get(TaskType.QUERY_EXPANSION),
            )
        )
        output = await module.run(
            QueryExpansionInput(query=query, history=history_context_var.get() or "")
        )
    except Exception:  # noqa: BLE001 — best-effort, fall back to the original query alone
        return []
    original = query.strip()
    extras = [q.strip() for q in output.queries if q.strip() and q.strip() != original][
        : settings.query_expansion_max_queries
    ]
    if settings.hyde_enabled and output.hypothetical_document.strip():
        extras.append(output.hypothetical_document.strip())
    # The rewritten queries themselves, not just how many: a bad expansion is
    # a common cause of "retrieval returned nothing relevant", and it's
    # otherwise invisible from the outside.
    update_current_span(metadata={"expanded_queries": json.dumps(extras)})
    return extras


def _trace_metadata(
    dense_count: int,
    sparse_count: int,
    graph_count: int,
    expansion_count: int,
    fused_count: int,
    reranked: list[FusedResult],
    titles: dict[str, str],
) -> dict[str, str]:
    """Per-result document/chunk provenance for the retrieval span
    (`update_current_span`) — this is what makes a retrieval trace
    answerable ("which document/chunk did this reply ground on?") instead of
    just showing that a search happened."""
    results = [
        {
            "document_id": r.chunk.document_id,
            "document_title": titles.get(r.chunk.document_id),
            "chunk_id": r.chunk.id,
            "page_no": r.chunk.page_no,
            "section_path": r.chunk.section_path,
            "figure_key": r.chunk.figure_key,
            "score": round(r.rrf_score, 4),
        }
        for r in reranked
    ]
    return {
        "dense_count": str(dense_count),
        "sparse_count": str(sparse_count),
        "graph_count": str(graph_count),
        "expansion_count": str(expansion_count),
        "fused_count": str(fused_count),
        "result_count": str(len(results)),
        "results": json.dumps(results),
    }


@observe(name="search_documents", kind=SpanKind.RETRIEVAL)
async def _search(query: str) -> str:
    update_current_observation(input=query)
    principal_ids = principal_ids_var.get()
    document_ids = document_ids_var.get()
    settings = get_settings()
    try:
        # Query transformation runs first (its own LLM call) so its extra
        # queries can be dense-searched concurrently with the original inside
        # the shared retrieval core.
        extra_queries = await _expand_query(query, settings)
        # Pass the store *factories*, not opened stores: `retrieve_chunks` runs
        # its channels concurrently and must give each its own session (an
        # `AsyncSession` forbids concurrent operations on its single connection).
        retrieval = await retrieve_chunks(
            query,
            settings=settings,
            chunk_store_factory=get_chunk_store,
            entity_store_factory=get_entity_store,
            extra_queries=extra_queries,
            principal_ids=principal_ids,
            document_ids=document_ids,
        )
        counts = retrieval.counts
        fused = retrieval.fused
        outcome = retrieval.rerank
        reranked = outcome.results
        try:
            with span("citation_titles", kind=SpanKind.RETRIEVAL):
                titles = await _document_titles(reranked)
        except Exception:  # noqa: BLE001 — a title lookup failure must not sink the search
            titles = {}
        try:
            with span("citation_as_of_dates", kind=SpanKind.RETRIEVAL):
                as_of = await _as_of_dates(reranked)
        except Exception:  # noqa: BLE001 — same: undated citations beat no answer
            as_of = {}
        # Confidence gating: only a real cross-encoder pass yields a calibrated
        # top score to compare against the (optional) threshold.
        min_confidence = settings.retrieval_min_confidence
        low_confidence = bool(
            min_confidence is not None
            and outcome.reranked
            and reranked
            and reranked[0].rrf_score < min_confidence
        )
        if tracing_enabled():
            update_current_span(
                metadata=_trace_metadata(
                    counts["dense"],
                    counts["sparse"],
                    counts["graph"],
                    counts["expansion"],
                    len(fused),
                    reranked,
                    titles,
                )
            )
            # Only a real cross-encoder pass produces a calibrated relevance
            # score; the degraded RRF-order fallback has no meaningful
            # confidence value to report.
            if outcome.reranked and reranked:
                score_current_trace(
                    name=_RETRIEVAL_CONFIDENCE_SCORE,
                    value=reranked[0].rrf_score,
                    data_type="NUMERIC",
                )
            if low_confidence:
                score_current_trace(
                    name=_RETRIEVAL_LOW_CONFIDENCE_SCORE, value=1.0, data_type="NUMERIC"
                )
        formatted = _format_results(reranked, titles, as_of)
        if low_confidence:
            formatted = f"{_LOW_CONFIDENCE_NOTE}\n\n{formatted}"
        update_current_observation(output=formatted)
        return wrap_untrusted_data(formatted)
    except Exception:  # noqa: BLE001 — the tool must never raise into the model loop
        return "Search is temporarily unavailable."


DOMAIN_TOOL: BaseTool = StructuredTool.from_function(
    name=_NAME,
    description=_DESCRIPTION,
    args_schema=_SearchQuery,
    coroutine=_search,
)
