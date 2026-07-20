"""The shared retrieval core (`retrieval.pipeline.retrieve_chunks`): the graph
channel is gated on the injected settings, expansion queries add dense searches,
per-channel counts are reported, and every limit/top_k comes from the injected
`RagSettings` (not `get_settings()`) — that injection is what lets an eval run
A/B a retrieval config. All channels + reranker are stubbed; no models/DB/network."""

from contextlib import asynccontextmanager

from retrieval.fuse import FusedResult
from retrieval.pipeline import retrieve_chunks
from retrieval.rerank import RerankOutcome
from settings import RagSettings
from storages.postgres.models import Chunk


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, document_id="doc-1", ordinal=0, text=f"text {chunk_id}")


def _factory(store):
    """`retrieve_chunks` takes store *factories* (an async context manager per
    concurrent channel, each its own session in production); here every channel
    just re-yields the same stub."""

    @asynccontextmanager
    async def _open():
        yield store

    return _open


class _FakeChunkStore:
    def __init__(self) -> None:
        self.sparse_limit: int | None = None

    async def sparse_search(self, *, query, limit, principal_ids=None, document_ids=None):
        self.sparse_limit = limit
        return [(_chunk("sparse-1"), 0.5)]


class _StubReranker:
    def __init__(self) -> None:
        self.top_k: int | None = None

    async def rerank(self, query, candidates, top_k):
        self.top_k = top_k
        return RerankOutcome(results=candidates[:top_k], reranked=True)


async def _stub_embed_query(query):
    """The pipeline embeds the query once and shares that vector across channels;
    the channels themselves are stubbed here, so any vector will do — this just
    keeps the suite off a real model load."""
    return [0.1, 0.2, 0.3]


def _install(monkeypatch, *, dense_calls, graph_calls, reranker):
    async def _dense(
        query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
    ):
        dense_calls.append({"query": query, "limit": limit})
        return [(_chunk(f"dense-{query}"), 0.1)]

    async def _graph(query, **kwargs):
        graph_calls.append({"query": query, **kwargs})
        return [(_chunk("graph-1"), 0.2)]

    monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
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
        chunk_store_factory=_factory(store),
        entity_store_factory=_factory(object()),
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
        "q",
        settings=settings,
        chunk_store_factory=_factory(_FakeChunkStore()),
        entity_store_factory=_factory(object()),
    )

    assert graph_calls == []
    assert outcome.counts["graph"] == 0
    assert outcome.counts["expansion"] == 0


async def test_channel_failure_degrades_not_raises(monkeypatch):
    reranker = _StubReranker()

    async def _boom_dense(
        query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
    ):
        raise RuntimeError("embedding down")

    async def _graph(query, **kwargs):
        return [(_chunk("graph-1"), 0.2)]

    monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
    monkeypatch.setattr("retrieval.pipeline.dense_search", _boom_dense)
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph)
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: reranker)

    settings = RagSettings(_env_file=None, graph_retrieval_enabled=True)
    outcome = await retrieve_chunks(
        "q",
        settings=settings,
        chunk_store_factory=_factory(_FakeChunkStore()),
        entity_store_factory=_factory(object()),
    )

    # Dense blew up (counted 0) but sparse + graph still contributed.
    assert outcome.counts["dense"] == 0
    assert outcome.counts["sparse"] == 1
    assert outcome.counts["graph"] == 1
    assert isinstance(outcome.rerank, RerankOutcome)
    assert all(isinstance(r, FusedResult) for r in outcome.fused)


class _CountingReranker:
    """Records how many candidates actually reached the cross-encoder — the
    number the rerank's wall-clock cost scales with."""

    def __init__(self) -> None:
        self.candidate_count: int | None = None

    async def rerank(self, query, candidates, top_k):
        self.candidate_count = len(candidates)
        return RerankOutcome(results=candidates[:top_k], reranked=True)


def _install_many(monkeypatch, *, reranker, per_channel):
    async def _dense(
        query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
    ):
        return [(_chunk(f"dense-{query}-{i}"), 0.1) for i in range(per_channel)]

    async def _graph(query, **kwargs):
        return [(_chunk(f"graph-{i}"), 0.2) for i in range(per_channel)]

    monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
    monkeypatch.setattr("retrieval.pipeline.dense_search", _dense)
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph)
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: reranker)


async def test_rerank_candidates_caps_what_reaches_the_cross_encoder(monkeypatch):
    """The per-channel limits alone don't bound the reranker's input — query
    expansion multiplies the dense channel — so the fused list is truncated
    before the (CPU-bound, per-candidate-cost) rerank."""
    reranker = _CountingReranker()
    _install_many(monkeypatch, reranker=reranker, per_channel=20)

    settings = RagSettings(
        _env_file=None,
        graph_retrieval_enabled=True,
        retrieval_rerank_candidates=30,
        retrieval_rerank_top_k=5,
    )
    outcome = await retrieve_chunks(
        "q",
        settings=settings,
        chunk_store_factory=_factory(_FakeChunkStore()),
        entity_store_factory=_factory(object()),
        extra_queries=["alt", "hyde", "third"],
    )

    # 5 dense-ish channels x20 + graph x20 + 1 sparse row = well over the cap.
    assert len(outcome.fused) > 30
    assert reranker.candidate_count == 30
    # `fused` still reports the full candidate set for tracing/eval purposes.
    assert len(outcome.rerank.results) == 5


async def test_rerank_candidates_zero_means_no_cap(monkeypatch):
    reranker = _CountingReranker()
    _install_many(monkeypatch, reranker=reranker, per_channel=20)

    settings = RagSettings(
        _env_file=None,
        graph_retrieval_enabled=True,
        retrieval_rerank_candidates=0,
    )
    outcome = await retrieve_chunks(
        "q",
        settings=settings,
        chunk_store_factory=_factory(_FakeChunkStore()),
        entity_store_factory=_factory(object()),
    )

    assert reranker.candidate_count == len(outcome.fused)


async def test_query_embedded_once_and_shared_across_channels(monkeypatch):
    """Dense and graph search the same vector; embedding per channel would pay
    a second forward pass through a model that serializes per process."""
    embed_calls: list[str] = []
    seen: dict[str, object] = {}

    async def _embed(query):
        embed_calls.append(query)
        return [0.5, 0.5]

    async def _dense(
        query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
    ):
        seen[f"dense-{query}"] = embedding
        return []

    async def _graph(query, **kwargs):
        seen["graph"] = kwargs.get("embedding")
        return []

    monkeypatch.setattr("retrieval.pipeline.embed_query", _embed)
    monkeypatch.setattr("retrieval.pipeline.dense_search", _dense)
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph)
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: _StubReranker())

    settings = RagSettings(_env_file=None, graph_retrieval_enabled=True)
    await retrieve_chunks(
        "q",
        settings=settings,
        chunk_store_factory=_factory(_FakeChunkStore()),
        entity_store_factory=_factory(object()),
    )

    assert embed_calls == ["q"]
    assert seen["dense-q"] == [0.5, 0.5]
    assert seen["graph"] == [0.5, 0.5]
