"""Reciprocal rank fusion — combines N ranked result lists by rank position
only, never by directly comparing heterogeneous scores (cosine distance vs.
`ts_rank` are not on the same scale)."""

from dataclasses import dataclass

from storages.postgres.models import Chunk


@dataclass
class FusedResult:
    chunk: Chunk
    rrf_score: float


def reciprocal_rank_fusion(
    *result_lists: list[tuple[Chunk, float]], k: int = 60
) -> list[FusedResult]:
    """`result_lists` are already rank-ordered (best first); each list's own
    score values are ignored beyond ordering. A chunk's fused score is the
    sum of `1 / (k + rank)` across every list it appears in (rank is
    0-indexed), so a chunk ranked highly by multiple retrieval strategies
    outranks one that only one strategy found."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, (chunk, _score) in enumerate(results):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[chunk.id] = chunk
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [FusedResult(chunk=chunks[chunk_id], rrf_score=score) for chunk_id, score in ranked]
