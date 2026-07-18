"""Cross-encoder reranking of RRF-fused candidates. Model loading lives in
`ai_gateway.reranking` (provider/model-loading libraries are confined to
`ai_gateway`); this module just shapes the call and degrades gracefully."""

from typing import Protocol

from ai_gateway.reranking import rerank_scores
from retrieval.fuse import FusedResult
from settings import get_settings


class RerankOutcome:
    """`results` is the top-`k` list either way; `reranked` distinguishes an
    actual cross-encoder pass (`results`' scores are calibrated relevance
    scores) from the degraded RRF-order fallback (`results`' scores are
    rank-fusion scores, not comparable to a reranked run's) — callers that
    want to treat the top score as a confidence signal must check this
    first."""

    __slots__ = ("results", "reranked")

    def __init__(self, results: list[FusedResult], reranked: bool):
        self.results = results
        self.reranked = reranked


class Reranker(Protocol):
    async def rerank(
        self, query: str, candidates: list[FusedResult], top_k: int
    ) -> RerankOutcome: ...


class CrossEncoderReranker:
    """Scores `(context_header + "\\n\\n" + text)` — the same text that was
    embedded — not bare `text`, so the reranker's score matches what made
    the chunk findable in the first place. Falls back to the RRF order
    (already-fused input) unreranked if the cross-encoder model can't
    load."""

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or get_settings().reranker_model

    async def rerank(self, query: str, candidates: list[FusedResult], top_k: int) -> RerankOutcome:
        if not candidates:
            return RerankOutcome(results=[], reranked=False)
        pairs = [
            (
                query,
                f"{c.chunk.context_header}\n\n{c.chunk.text}"
                if c.chunk.context_header
                else c.chunk.text,
            )
            for c in candidates
        ]
        scores = await rerank_scores(self._model_name, pairs)
        if scores is None:
            return RerankOutcome(results=candidates[:top_k], reranked=False)
        rescored = [
            FusedResult(chunk=c.chunk, rrf_score=score) for c, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda r: r.rrf_score, reverse=True)
        return RerankOutcome(results=rescored[:top_k], reranked=True)


_default_reranker: CrossEncoderReranker | None = None


def get_reranker(model_name: str | None = None) -> Reranker:
    """Process-lifetime default reranker (model swap point — e.g. a future
    Cohere Rerank implementation would satisfy the same `Reranker` Protocol
    and be injected here instead)."""
    global _default_reranker
    if model_name is not None:
        return CrossEncoderReranker(model_name)
    if _default_reranker is None:
        _default_reranker = CrossEncoderReranker()
    return _default_reranker
