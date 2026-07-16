"""`search_documents` — the core RAG capability: dense+sparse hybrid search
over ingested business documents, RRF-fused and reranked. Assembled here
(the single place `tools/__init__.py` imports unconditionally) mirroring how
`tools.escalation.agent` used to be the one place `escalation_tools_agent`
was built.
"""

import asyncio

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from observability.otel import observe
from pkg.utils import wrap_untrusted_data
from retrieval.dense import dense_search
from retrieval.fuse import reciprocal_rank_fusion
from retrieval.rerank import get_reranker
from storages.postgres.models import SpanKind
from storages.providers import get_chunk_store

_NAME = "search_documents"
_DESCRIPTION = (
    "Search the ingested business knowledge base (documents, reports, policies) for "
    "passages relevant to a question. Always call this before answering a question that "
    "could be grounded in the knowledge base. Returns numbered, citable passages."
)

_DENSE_LIMIT = 20
_SPARSE_LIMIT = 20
_RERANK_TOP_K = 5


class _SearchQuery(BaseModel):
    query: str = Field(description="A natural-language search query over the knowledge base.")


def _format_results(results) -> str:
    if not results:
        return "No relevant documents found."
    lines = []
    for i, fused in enumerate(results, start=1):
        chunk = fused.chunk
        location = f"p.{chunk.page_no}" if chunk.page_no is not None else ""
        section = chunk.section_path or ""
        figure = f" (figure: {chunk.figure_key})" if chunk.figure_key else ""
        header = ", ".join(part for part in (location, section) if part)
        lines.append(f"[{i}] {header}{figure}\n{chunk.text}")
    return "\n\n".join(lines)


@observe(name="search_documents", kind=SpanKind.RETRIEVAL)
async def _search(query: str) -> str:
    try:
        async with get_chunk_store() as chunk_store:
            dense_results, sparse_results = await asyncio.gather(
                dense_search(query, chunk_store=chunk_store, limit=_DENSE_LIMIT),
                chunk_store.sparse_search(query=query, limit=_SPARSE_LIMIT),
                return_exceptions=True,
            )
        if isinstance(dense_results, BaseException):
            dense_results = []
        if isinstance(sparse_results, BaseException):
            sparse_results = []
        fused = reciprocal_rank_fusion(dense_results, sparse_results)
        reranked = get_reranker().rerank(query, fused, top_k=_RERANK_TOP_K)
        return wrap_untrusted_data(_format_results(reranked))
    except Exception:  # noqa: BLE001 — the tool must never raise into the model loop
        return "Search is temporarily unavailable."


DOMAIN_TOOL: BaseTool = StructuredTool.from_function(
    name=_NAME,
    description=_DESCRIPTION,
    args_schema=_SearchQuery,
    coroutine=_search,
)
