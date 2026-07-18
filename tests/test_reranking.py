"""`ai_gateway.reranking` — the cross-encoder pass runs off the event loop and
under a concurrency bound, and degrades to `None` rather than raising.

The offload is the load-bearing property: a cross-encoder costs tens of
milliseconds *per candidate pair*, so a normal fused list is seconds of CPU. Run
inline that stalls every other request in the process (SSE streams, health
checks), which is a much worse failure than the latency itself. No real model is
loaded here — `_load_cross_encoder` is stubbed."""

import asyncio
import threading

import httpx
import pytest

from ai_gateway import reranking
from ai_gateway.settings import Settings


@pytest.fixture(autouse=True)
def _reset_semaphore(monkeypatch):
    """The bound is a lazily-built module global; reset it so a test's settings
    override actually sizes it."""
    monkeypatch.setattr(reranking, "_SEMAPHORE", None)


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch):
    """Pin settings to defaults (no `.env`) so a developer's real
    RERANKER_ENDPOINT never leaks in and routes a test's rerank at a live TEI
    host — per the repo's `Settings(_env_file=None)` rule. The remote-path tests
    override `get_settings` again in their own scope."""
    monkeypatch.setattr(reranking, "get_settings", lambda: Settings(_env_file=None))


def _install_mock_httpx(monkeypatch, handler):
    """Route the module's `httpx.AsyncClient` through a `MockTransport` so the
    remote-rerank path runs end-to-end with no network."""
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(handler))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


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
        reranking,
        "get_settings",
        lambda: type("S", (), {"rerank_max_concurrency": 2, "reranker_endpoint": None})(),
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


class TestRemoteEndpoint:
    """With `Settings.reranker_endpoint` set, pairs are scored over HTTP by a
    TEI /rerank server instead of the in-process CrossEncoder. The remote path
    degrades to the local pass on failure (which itself degrades to None), and
    only engages for a single-query batch — TEI's /rerank takes one query."""

    def _remote_settings(self, monkeypatch, endpoint="http://tei:8081"):
        settings = Settings(_env_file=None, reranker_endpoint=endpoint)
        monkeypatch.setattr(reranking, "get_settings", lambda: settings)
        return settings

    async def test_rerank_remote_rescatters_scores_into_input_order(self, monkeypatch):
        captured = {}

        def handler(request):
            captured["path"] = request.url.path
            # TEI returns rows sorted by score, NOT in input order.
            return httpx.Response(
                200,
                json=[
                    {"index": 2, "score": 0.9},
                    {"index": 0, "score": 0.1},
                    {"index": 1, "score": 0.5},
                ],
            )

        _install_mock_httpx(monkeypatch, handler)
        scores = await reranking._rerank_remote(
            "http://tei:8081", [("q", "a"), ("q", "b"), ("q", "c")], 60.0
        )
        assert scores == [0.1, 0.5, 0.9]  # re-scattered back to input order
        assert captured["path"] == "/rerank"

    async def test_configured_endpoint_routes_remote_and_skips_local(self, monkeypatch):
        self._remote_settings(monkeypatch)
        _stub_model(
            monkeypatch,
            lambda pairs: pytest.fail("must not run the local pass when a remote endpoint is set"),
        )
        seen = {}

        async def _fake_remote(base_url, pairs, timeout):
            seen.update(base_url=base_url, timeout=timeout)
            return [0.5, 0.6]

        monkeypatch.setattr(reranking, "_rerank_remote", _fake_remote)
        scores = await reranking.rerank_scores("m", [("q", "a"), ("q", "b")])
        assert scores == [0.5, 0.6]
        assert seen["base_url"] == "http://tei:8081"

    async def test_remote_failure_falls_back_to_local_pass(self, monkeypatch):
        self._remote_settings(monkeypatch)

        async def _boom(*a, **k):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(reranking, "_rerank_remote", _boom)
        _stub_model(monkeypatch, lambda pairs: [0.42])
        scores = await reranking.rerank_scores("m", [("q", "a")])
        assert scores == [0.42]  # local CrossEncoder ran after the remote blip

    async def test_mixed_query_batch_stays_local(self, monkeypatch):
        # TEI /rerank is single-query; a pair list with differing queries must
        # not be sent (it would score every text against just the first query).
        self._remote_settings(monkeypatch)
        monkeypatch.setattr(
            reranking,
            "_rerank_remote",
            lambda *a, **k: pytest.fail("mixed-query batch must not go remote"),
        )
        _stub_model(monkeypatch, lambda pairs: [0.1, 0.2])
        scores = await reranking.rerank_scores("m", [("q1", "a"), ("q2", "b")])
        assert scores == [0.1, 0.2]
