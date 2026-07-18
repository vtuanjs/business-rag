"""Cross-encoder reranking — a narrower capability than `AIGateway.chat`,
kept as its own small module for the same reason `ai_gateway.embeddings` is:
a different shape (`CrossEncoder.predict`, not `ainvoke`) that doesn't
warrant gateway machinery. `sentence-transformers` is imported ONLY here, in
keeping with "provider SDKs / model-loading libraries imported ONLY inside
ai_gateway."
"""

import asyncio
import logging
import threading
from functools import lru_cache
from typing import Protocol

from ai_gateway.settings import get_settings

logger = logging.getLogger(__name__)

# Bounds how many cross-encoder passes run concurrently, sized from
# `Settings.rerank_max_concurrency` on first use.
#
# `threading.Semaphore` (not `asyncio.Semaphore`), acquired *inside* the worker
# thread — same reasoning as `ai_gateway.embeddings._MODEL_LOCKS`: the pass runs
# in a thread-pool worker and a process can hold several event loops (the API's,
# plus a background worker's), so the bound has to be at the thread level to
# mean anything. A waiting caller blocks its pool thread, never its event loop.
_SEMAPHORE: threading.Semaphore | None = None
_SEMAPHORE_GUARD = threading.Lock()


class _CrossEncoderLike(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


def _semaphore() -> threading.Semaphore:
    global _SEMAPHORE
    if _SEMAPHORE is None:
        with _SEMAPHORE_GUARD:
            if _SEMAPHORE is None:
                _SEMAPHORE = threading.Semaphore(max(1, get_settings().rerank_max_concurrency))
    return _SEMAPHORE


@lru_cache
def _load_cross_encoder(model_name: str) -> _CrossEncoderLike:
    """Loads (and caches, once per process) a `sentence_transformers.
    CrossEncoder` — deferred import, same optional-`huggingface`-extra
    reasoning as `ai_gateway.embeddings.build_embeddings_model`.

    `max_length` is capped from `Settings.reranker_max_length`: a reranker like
    bge-reranker-v2-m3 otherwise tokenizes to its full (multi-thousand-token)
    context window, and cross-encoder cost scales ~quadratically with sequence
    length — so the cap is the dominant lever on rerank latency."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, max_length=get_settings().reranker_max_length)


def _predict_bounded(model_name: str, pairs: list[tuple[str, str]]) -> list[float]:
    """One forward pass, under the concurrency bound. Called in a worker thread
    (via `asyncio.to_thread`) so neither the blocking semaphore wait nor the
    pass itself reaches the event loop."""
    with _semaphore():
        model = _load_cross_encoder(model_name)
        return [float(s) for s in model.predict(pairs)]


async def prewarm_reranker(model_name: str) -> bool:
    """Load and cache the cross-encoder ahead of the first request, by running
    one throwaway `predict` — so no search pays the (seconds-long, 568M-param)
    model load *inside* its `retrieval.rerank` span. Best-effort like
    `ai_gateway.embeddings.prewarm_embeddings`: returns whether the model is
    usable (`False` if `sentence-transformers` isn't installed or the model
    can't load), never raises. Meant to be called once from startup/lifespan."""
    scores = await rerank_scores(model_name, [("warmup", "warmup")])
    return scores is not None


async def rerank_scores(model_name: str, pairs: list[tuple[str, str]]) -> list[float] | None:
    """Scores each `(query, candidate_text)` pair — higher is more relevant.
    Returns `None` (never raises) if the model can't load (e.g. the
    `huggingface` extra isn't installed), so callers degrade to
    "unreranked" rather than breaking.

    Async because the pass is CPU-bound and slow enough to matter: a
    cross-encoder scores on the order of tens of milliseconds *per pair*, so a
    normal fused candidate list costs seconds. Run inline it would stall the
    whole event loop for that long — every other request's SSE stream, every
    health check — which is a far worse failure than the latency itself. The
    work is offloaded to a thread pool and bounded by `_semaphore()`."""
    if not pairs:
        return []
    try:
        return await asyncio.to_thread(_predict_bounded, model_name, pairs)
    except Exception as exc:  # noqa: BLE001 — best-effort, caller degrades to unreranked
        logger.warning("rerank_scores: model %s failed: %s", model_name, exc)
        return None
