"""The settings-injected retrieval core shared by the live `search_documents`
tool and the offline retrieval-quality harness.

`retrieve_chunks` is the one place the multi-channel retrieval (dense + sparse +
graph + expansion) is gathered, RRF-fused, and reranked. It exists so the
harness (`evals.retrieval.default_search_retriever`) measures the *same* pipeline
production runs, and so both callers can be driven with an injected `RagSettings`
— which is what lets an admin A/B a retrieval config (graph channel, expansion,
limits) per eval run without an env change or restart. Every limit/toggle is read
from the injected `settings`, never `get_settings()`, so the override actually
bites.

Query expansion itself stays out of this module: the LLM call lives in
`modules.query_expansion` (via `tools.documents.search._expand_query`), and
`retrieval` must not depend on `modules` (import direction). The caller runs the
expansion and passes the resulting query strings in as `extra_queries`.
"""

import asyncio
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from observability.otel import span, traced, update_current_span
from retrieval.dense import dense_search
from retrieval.embed import embed_query
from retrieval.fuse import FusedResult, reciprocal_rank_fusion
from retrieval.graph import graph_search
from retrieval.rerank import RerankOutcome, get_reranker
from settings import RagSettings
from storages.interface import ChunkStore, EntityStore
from storages.postgres.models import SpanKind


@dataclass
class RetrievalOutcome:
    """The result of one `retrieve_chunks` call: the reranked top-k
    (`rerank.results`, with `rerank.reranked` distinguishing a real
    cross-encoder pass from the degraded RRF-order fallback), the full fused
    candidate list, and the per-channel contribution counts for tracing."""

    rerank: RerankOutcome
    fused: list[FusedResult]
    counts: dict[str, int]


async def retrieve_chunks(
    query: str,
    *,
    settings: RagSettings,
    chunk_store_factory: Callable[[], AbstractAsyncContextManager[ChunkStore]],
    entity_store_factory: Callable[[], AbstractAsyncContextManager[EntityStore]],
    extra_queries: Sequence[str] = (),
    document_ids: list[str] | None = None,
    principal_ids: list[tuple[str, str]] | None = None,
) -> RetrievalOutcome:
    """Run dense + sparse + (graph, if enabled) + one dense search per
    `extra_queries` entry concurrently, RRF-fuse them, and cross-encoder rerank
    to the top `settings.retrieval_rerank_top_k`. Per-channel failures degrade to
    an empty list (`return_exceptions=True`) rather than sinking the whole
    search — same contract the live tool relied on.

    `document_ids`, when given, scopes every channel to that document set —
    the "stay on document" pin (`tools.documents.search`) — ANDed alongside
    `principal_ids`' ACL filter, never replacing it.

    Takes store *factories* (each an async context manager), not already-open
    stores: the channels run concurrently, and an `AsyncSession` owns a single
    DB connection that forbids concurrent operations ("this session is
    provisioning a new connection; concurrent operations are not permitted").
    So every channel opens its **own** store — hence its own session — for the
    duration of its query, and they no longer race on one connection."""
    # Label each task so the fused count per channel is reportable without
    # positional bookkeeping — RRF is order-agnostic, so the fused ranking
    # doesn't care which list is which.
    # Embedded once here rather than inside each channel: `dense_search` and
    # `graph_search` both search on the *same* query vector, and each computing
    # it independently pays a second forward pass through a model that
    # serializes per-process anyway (`ai_gateway.embeddings._MODEL_LOCKS`).
    # `None` (the model is unavailable) is passed through unchanged — both
    # channels already degrade to an empty list on it.
    with span("retrieval.embed_query", kind=SpanKind.EMBEDDING):
        query_embedding = await embed_query(query)

    # Each channel opens its own store (its own session) for the length of its
    # query — see the docstring: the concurrent channels must not share one
    # `AsyncSession`. `embedding` is threaded through only for the original
    # query (dense + graph search the shared query vector); an expanded query
    # differs, so it re-embeds by passing `None`.
    async def _dense_channel(q: str, embedding: list[float] | None) -> list:
        async with chunk_store_factory() as store:
            return await dense_search(
                q,
                chunk_store=store,
                limit=settings.retrieval_dense_limit,
                document_ids=document_ids,
                principal_ids=principal_ids,
                embedding=embedding,
            )

    async def _sparse_channel() -> list:
        async with chunk_store_factory() as store:
            return await store.sparse_search(
                query=query,
                limit=settings.retrieval_sparse_limit,
                document_ids=document_ids,
                principal_ids=principal_ids,
            )

    async def _graph_channel() -> list:
        async with entity_store_factory() as store:
            return await graph_search(
                query,
                entity_store=store,
                entity_limit=settings.graph_retrieval_entity_limit,
                hops=settings.graph_retrieval_hops,
                chunk_limit=settings.graph_retrieval_chunk_limit,
                cross_document=settings.graph_retrieval_cross_document,
                fuzzy=settings.graph_retrieval_fuzzy,
                fuzzy_threshold=settings.graph_retrieval_fuzzy_threshold,
                document_ids=document_ids,
                principal_ids=principal_ids,
                embedding=query_embedding,
            )

    # Every channel is awaited inside its own span (`traced`) so the waterfall
    # attributes the wall-clock time to the channel that actually spent it —
    # they run concurrently, so the parent's duration is just the slowest one
    # and says nothing about which that was.
    labels: list[str] = ["dense", "sparse"]
    tasks = [
        traced(
            "retrieval.dense",
            _dense_channel(query, query_embedding),
            kind=SpanKind.RETRIEVAL,
        ),
        traced("retrieval.sparse", _sparse_channel(), kind=SpanKind.RETRIEVAL),
    ]
    if settings.graph_retrieval_enabled:
        labels.append("graph")
        tasks.append(traced("retrieval.graph", _graph_channel(), kind=SpanKind.RETRIEVAL))
    # Numbered per expanded query: they're separate dense searches with
    # different latencies, and an unnumbered name makes N identical rows.
    for index, expanded in enumerate(extra_queries):
        labels.append("expansion")
        tasks.append(
            traced(
                f"retrieval.expansion[{index}]",
                _dense_channel(expanded, None),
                kind=SpanKind.RETRIEVAL,
            )
        )
    gathered = await asyncio.gather(*tasks, return_exceptions=True)

    result_lists: list[list] = []
    counts = {"dense": 0, "sparse": 0, "graph": 0, "expansion": 0}
    failures: dict[str, str] = {}
    for label, res in zip(labels, gathered):
        if isinstance(res, BaseException):
            # A channel degrading to [] is invisible in the counts alone —
            # an empty channel and a broken one look identical.
            failures[label] = f"{type(res).__name__}: {res}"
            rows = []
        else:
            rows = res
        result_lists.append(rows)
        counts[label] += len(rows)
    with span("retrieval.fuse", kind=SpanKind.RETRIEVAL):
        fused = reciprocal_rank_fusion(*result_lists)
    update_current_span(
        metadata={
            **{f"{label}_count": count for label, count in counts.items()},
            "fused_count": len(fused),
            "channel_failures": failures or "none",
        }
    )
    # Truncate *after* fusion, not per channel: RRF needs each channel's full
    # ranking to score agreement across them, but the cross-encoder — the
    # expensive step — only needs the head that could plausibly survive into
    # `retrieval_rerank_top_k`.
    candidates = (
        fused[: settings.retrieval_rerank_candidates]
        if settings.retrieval_rerank_candidates > 0
        else fused
    )
    # The cross-encoder is the pipeline's CPU-bound hot spot (tens of ms per
    # pair, bounded by `rerank_max_concurrency`), so its own span — with the
    # candidate count that drives the cost — is the first thing to look at
    # when retrieval is slow.
    with span("retrieval.rerank", kind=SpanKind.RETRIEVAL):
        update_current_span(
            metadata={
                "candidate_count": len(candidates),
                "top_k": settings.retrieval_rerank_top_k,
            }
        )
        rerank = await get_reranker().rerank(
            query, candidates, top_k=settings.retrieval_rerank_top_k
        )
        update_current_span(metadata={"reranked": rerank.reranked})
    return RetrievalOutcome(rerank=rerank, fused=fused, counts=counts)
