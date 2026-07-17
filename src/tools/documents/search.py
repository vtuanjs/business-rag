"""`search_documents` — the core RAG capability: dense+sparse hybrid search
over ingested business documents, RRF-fused and reranked. Assembled here
(the single place `tools/__init__.py` imports unconditionally) mirroring how
`tools.escalation.agent` used to be the one place `escalation_tools_agent`
was built.
"""

import asyncio
import json
from contextvars import ContextVar

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from observability.otel import (
    observe,
    score_current_trace,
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
from retrieval.dense import dense_search
from retrieval.fuse import FusedResult, reciprocal_rank_fusion
from retrieval.graph import graph_search
from retrieval.rerank import get_reranker
from settings import RagSettings, get_settings
from storages.postgres.models import SpanKind
from storages.providers import get_chunk_store, get_document_store, get_entity_store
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
            "with no other conversation context attached."
        )
    )


async def _document_titles(reranked: list[FusedResult]) -> dict[str, str]:
    """Titles for the documents behind `reranked`'s chunks — looked up once
    so both the model-facing citation text and the trace metadata can name
    the source document, not just its page/section."""
    document_ids = {r.chunk.document_id for r in reranked}
    if not document_ids:
        return {}
    async with get_document_store() as document_store:
        documents = await asyncio.gather(*(document_store.get(doc_id) for doc_id in document_ids))
    return {doc.id: doc.title for doc in documents if doc is not None and doc.title}


def _format_results(results: list[FusedResult], titles: dict[str, str]) -> str:
    if not results:
        return "No relevant documents found."
    lines = []
    for i, fused in enumerate(results, start=1):
        chunk = fused.chunk
        title = titles.get(chunk.document_id, "")
        location = f"p.{chunk.page_no}" if chunk.page_no is not None else ""
        section = chunk.section_path or ""
        figure = f" (figure: {chunk.figure_key})" if chunk.figure_key else ""
        header = ", ".join(part for part in (title, location, section) if part)
        lines.append(f"[{i}] {header}{figure}\n{chunk.text}")
    return "\n\n".join(lines)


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
        output = await module.run(QueryExpansionInput(query=query))
    except Exception:  # noqa: BLE001 — best-effort, fall back to the original query alone
        return []
    original = query.strip()
    extras = [q.strip() for q in output.queries if q.strip() and q.strip() != original][
        : settings.query_expansion_max_queries
    ]
    if settings.hyde_enabled and output.hypothetical_document.strip():
        extras.append(output.hypothetical_document.strip())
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
    settings = get_settings()
    graph_enabled = settings.graph_retrieval_enabled
    try:
        # Query transformation runs first (its own LLM call) so its extra
        # queries can be dense-searched concurrently with the original below.
        extra_queries = await _expand_query(query, settings)
        # Label each retrieval task so the fused count per channel is reportable
        # without positional bookkeeping — RRF is order-agnostic, so the fused
        # ranking doesn't care which list is which.
        labels: list[str] = ["dense", "sparse"]
        async with get_chunk_store() as chunk_store, get_entity_store() as entity_store:
            tasks = [
                dense_search(
                    query,
                    chunk_store=chunk_store,
                    limit=settings.retrieval_dense_limit,
                    principal_ids=principal_ids,
                ),
                chunk_store.sparse_search(
                    query=query, limit=settings.retrieval_sparse_limit, principal_ids=principal_ids
                ),
            ]
            if graph_enabled:
                labels.append("graph")
                tasks.append(
                    graph_search(
                        query,
                        entity_store=entity_store,
                        entity_limit=settings.graph_retrieval_entity_limit,
                        hops=settings.graph_retrieval_hops,
                        chunk_limit=settings.graph_retrieval_chunk_limit,
                        cross_document=settings.graph_retrieval_cross_document,
                        fuzzy=settings.graph_retrieval_fuzzy,
                        fuzzy_threshold=settings.graph_retrieval_fuzzy_threshold,
                        principal_ids=principal_ids,
                    )
                )
            for expanded in extra_queries:
                labels.append("expansion")
                tasks.append(
                    dense_search(
                        expanded,
                        chunk_store=chunk_store,
                        limit=settings.retrieval_dense_limit,
                        principal_ids=principal_ids,
                    )
                )
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
        result_lists: list[list] = []
        counts = {"dense": 0, "sparse": 0, "graph": 0, "expansion": 0}
        for label, res in zip(labels, gathered):
            rows = res if not isinstance(res, BaseException) else []
            result_lists.append(rows)
            counts[label] += len(rows)
        fused = reciprocal_rank_fusion(*result_lists)
        outcome = get_reranker().rerank(query, fused, top_k=settings.retrieval_rerank_top_k)
        reranked = outcome.results
        try:
            titles = await _document_titles(reranked)
        except Exception:  # noqa: BLE001 — a title lookup failure must not sink the search
            titles = {}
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
        formatted = _format_results(reranked, titles)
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
