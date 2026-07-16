"""Cross-encoder reranking — a narrower capability than `AIGateway.chat`,
kept as its own small module for the same reason `ai_gateway.embeddings` is:
a different shape (`CrossEncoder.predict`, not `ainvoke`) that doesn't
warrant gateway machinery. `sentence-transformers` is imported ONLY here, in
keeping with "provider SDKs / model-loading libraries imported ONLY inside
ai_gateway."
"""

import logging
from functools import lru_cache
from typing import Protocol

logger = logging.getLogger(__name__)


class _CrossEncoderLike(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@lru_cache
def _load_cross_encoder(model_name: str) -> _CrossEncoderLike:
    """Loads (and caches, once per process) a `sentence_transformers.
    CrossEncoder` — deferred import, same optional-`huggingface`-extra
    reasoning as `ai_gateway.embeddings.build_embeddings_model`."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_scores(model_name: str, pairs: list[tuple[str, str]]) -> list[float] | None:
    """Scores each `(query, candidate_text)` pair — higher is more relevant.
    Returns `None` (never raises) if the model can't load (e.g. the
    `huggingface` extra isn't installed), so callers degrade to
    "unreranked" rather than breaking."""
    if not pairs:
        return []
    try:
        model = _load_cross_encoder(model_name)
        return [float(s) for s in model.predict(pairs)]
    except Exception as exc:  # noqa: BLE001 — best-effort, caller degrades to unreranked
        logger.warning("rerank_scores: model %s failed: %s", model_name, exc)
        return None
