"""The shared retrieval core (`retrieval.pipeline.retrieve_chunks`): the graph
channel is gated on the injected settings, expansion queries add dense searches,
per-channel counts are reported, and every limit/top_k comes from the injected
`RagSettings` (not `get_settings()`) — that injection is what lets an eval run
A/B a retrieval config. All channels + reranker are stubbed; no models/DB/network."""

from retrieval.fuse import FusedResult
from retrieval.pipeline import retrieve_chunks
from retrieval.rerank import RerankOutcome
from settings import RagSettings
from storages.postgres.models import Chunk


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, document_id="doc-1", ordinal=0, text=f"text {chunk_id}")


class _FakeChunkStore:
    def __init__(self) -> None:
        self.sparse_limit: int | None = None

    async def sparse_search(self, *, query, limit, principal_ids=None):
        self.sparse_limit = limit
        return [(_chunk("sparse-1"), 0.5)]


class _StubReranker:
    def __init__(self) -> None:
        self.top_k: int | None = None

    def rerank(self, query, candidates, top_k):
        self.top_k = top_k
        return RerankOutcome(results=candidates[:top_k], reranked=True)


def _install(monkeypatch, *, dense_calls, graph_calls, reranker):
    async def _dense(query, *, chunk_store, limit, principal_ids=None):
        dense_calls.append({"query": query, "limit": limit})
        return [(_chunk(f"dense-{query}"), 0.1)]

    async def _graph(query, **kwargs):
        graph_calls.append({"query": query, **kwargs})
        return [(_chunk("graph-1"), 0.2)]

    monkeypatch.setattr("retrieval.pipeline.dense_search", _dense)
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph)
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: reranker)


async def test_channels_counts_and_injected_limits(monkeypatch):
    dense_calls: list[dict] = []
    graph_calls: list[dict] = []
    reranker = _StubReranker()
    _install(monkeypatch, dense_calls=dense_calls, graph_calls=graph_calls, reranker=reranker)

    settings = RagSettings(
        _env_file=None,
        graph_retrieval_enabled=True,
        retrieval_dense_limit=7,
        retrieval_sparse_limit=9,
        retrieval_rerank_top_k=3,
    )
    store = _FakeChunkStore()
    outcome = await retrieve_chunks(
        "q",
        settings=settings,
        chunk_store=store,
        entity_store=object(),
        extra_queries=["alt", "hyde"],
    )

    # dense: original + 2 expansions, all at the injected dense limit.
    assert [c["query"] for c in dense_calls] == ["q", "alt", "hyde"]
    assert {c["limit"] for c in dense_calls} == {7}
    assert store.sparse_limit == 9
    assert reranker.top_k == 3
    assert len(graph_calls) == 1
    # One row from each of: dense(q), sparse, graph, expansion(alt), expansion(hyde).
    assert outcome.counts == {"dense": 1, "sparse": 1, "graph": 1, "expansion": 2}


async def test_graph_skipped_when_disabled(monkeypatch):
    dense_calls: list[dict] = []
    graph_calls: list[dict] = []
    _install(
        monkeypatch, dense_calls=dense_calls, graph_calls=graph_calls, reranker=_StubReranker()
    )

    settings = RagSettings(_env_file=None, graph_retrieval_enabled=False)
    outcome = await retrieve_chunks(
        "q", settings=settings, chunk_store=_FakeChunkStore(), entity_store=object()
    )

    assert graph_calls == []
    assert outcome.counts["graph"] == 0
    assert outcome.counts["expansion"] == 0


async def test_channel_failure_degrades_not_raises(monkeypatch):
    reranker = _StubReranker()

    async def _boom_dense(query, *, chunk_store, limit, principal_ids=None):
        raise RuntimeError("embedding down")

    async def _graph(query, **kwargs):
        return [(_chunk("graph-1"), 0.2)]

    monkeypatch.setattr("retrieval.pipeline.dense_search", _boom_dense)
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph)
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: reranker)

    settings = RagSettings(_env_file=None, graph_retrieval_enabled=True)
    outcome = await retrieve_chunks(
        "q", settings=settings, chunk_store=_FakeChunkStore(), entity_store=object()
    )

    # Dense blew up (counted 0) but sparse + graph still contributed.
    assert outcome.counts["dense"] == 0
    assert outcome.counts["sparse"] == 1
    assert outcome.counts["graph"] == 1
    assert isinstance(outcome.rerank, RerankOutcome)
    assert all(isinstance(r, FusedResult) for r in outcome.fused)
