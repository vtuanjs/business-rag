"""`ai_gateway.reranking` — the cross-encoder pass runs off the event loop and
under a concurrency bound, and degrades to `None` rather than raising.

The offload is the load-bearing property: a cross-encoder costs tens of
milliseconds *per candidate pair*, so a normal fused list is seconds of CPU. Run
inline that stalls every other request in the process (SSE streams, health
checks), which is a much worse failure than the latency itself. No real model is
loaded here — `_load_cross_encoder` is stubbed."""

import asyncio
import threading

import pytest

from ai_gateway import reranking


@pytest.fixture(autouse=True)
def _reset_semaphore(monkeypatch):
    """The bound is a lazily-built module global; reset it so a test's settings
    override actually sizes it."""
    monkeypatch.setattr(reranking, "_SEMAPHORE", None)


def _stub_model(monkeypatch, predict):
    class _Model:
        def predict(self, pairs):
            return predict(pairs)

    monkeypatch.setattr(reranking, "_load_cross_encoder", lambda name: _Model())


async def test_empty_pairs_short_circuits(monkeypatch):
    _stub_model(monkeypatch, lambda pairs: pytest.fail("should not load a model"))
    assert await reranking.rerank_scores("some-model", []) == []


async def test_scores_returned_as_floats(monkeypatch):
    _stub_model(monkeypatch, lambda pairs: [1, 2, 3])
    scores = await reranking.rerank_scores("some-model", [("q", "a")] * 3)
    assert scores == [1.0, 2.0, 3.0]
    assert all(isinstance(s, float) for s in scores)


async def test_model_failure_degrades_to_none(monkeypatch):
    def _boom(pairs):
        raise RuntimeError("weights missing")

    _stub_model(monkeypatch, _boom)
    assert await reranking.rerank_scores("some-model", [("q", "a")]) is None


async def test_runs_off_the_event_loop(monkeypatch):
    """The pass must not execute on the calling thread — that's what keeps a
    multi-second rerank from freezing every concurrent request."""
    caller = threading.get_ident()
    ran_on: list[int] = []

    _stub_model(monkeypatch, lambda pairs: (ran_on.append(threading.get_ident()), [0.5])[1])
    await reranking.rerank_scores("some-model", [("q", "a")])

    assert ran_on and ran_on[0] != caller


async def test_event_loop_stays_responsive_during_a_slow_pass(monkeypatch):
    """A blocking pass must not delay other coroutines — the concrete symptom
    this offload exists to prevent."""
    ticks = 0

    async def _ticker():
        nonlocal ticks
        for _ in range(20):
            await asyncio.sleep(0.005)
            ticks += 1

    _stub_model(monkeypatch, lambda pairs: (threading.Event().wait(0.15), [0.5])[1])

    ticker = asyncio.create_task(_ticker())
    await reranking.rerank_scores("some-model", [("q", "a")])
    in_flight = ticks
    ticker.cancel()

    assert in_flight > 0, "event loop was blocked for the whole rerank"


async def test_concurrency_is_bounded(monkeypatch):
    """Concurrent passes queue at the configured bound instead of
    oversubscribing the CPU — torch already parallelizes one pass across cores,
    so unbounded reranks make every request slower than if they had waited."""
    monkeypatch.setattr(
        reranking, "get_settings", lambda: type("S", (), {"rerank_max_concurrency": 2})()
    )
    lock = threading.Lock()
    concurrent = 0
    peak = 0

    def _predict(pairs):
        nonlocal concurrent, peak
        with lock:
            concurrent += 1
            peak = max(peak, concurrent)
        threading.Event().wait(0.05)
        with lock:
            concurrent -= 1
        return [0.5]

    _stub_model(monkeypatch, _predict)
    await asyncio.gather(*(reranking.rerank_scores("some-model", [("q", "a")]) for _ in range(6)))

    assert peak <= 2
