"""Tests for ai_gateway.embeddings — no real provider/network, everything
stubbed by monkeypatching `build_embeddings_model`."""

import time

import pytest

from ai_gateway import embeddings as embeddings_module
from ai_gateway.embeddings import build_embeddings_model, embed_text, prewarm_embeddings
from ai_gateway.providers import Provider


class FakeEmbeddingsClient:
    # `embed_query` (sync), not `aembed_query`: `embed_text` deliberately calls
    # the sync method inside a lock on a worker thread rather than letting
    # LangChain's async wrapper dispatch it unguarded — see `_MODEL_LOCKS`.
    def __init__(self, vector=None, exc: Exception | None = None):
        self.vector = vector or [0.1, 0.2, 0.3]
        self.exc = exc
        self.calls = 0
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        self.texts.append(text)
        if self.exc:
            raise self.exc
        return self.vector


class TestBuildEmbeddingsModel:
    def test_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            build_embeddings_model("openai:text-embedding-3-small")

    def test_served_backend_is_rejected(self):
        # `ollama:` used to be a supported embedding backend. It was removed
        # because its quantized vectors don't share a space with the in-process
        # fp32 ones, so switching backends silently invalidated the indexed
        # corpus with nothing raising. Rejecting the id is what keeps that
        # failure mode unreachable rather than merely undocumented.
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            build_embeddings_model("ollama:bge-m3")

    def test_huggingface_embed_provider_builds_a_client(self, monkeypatch):
        # HuggingFaceEmbeddings downloads/loads model weights on construction
        # (network), and langchain_huggingface is an optional extra that may
        # not be installed in the keyless test env — so stand in a fake module
        # for the deferred import. We only assert the provider branch routes to
        # it with the parsed model name, not real loading.
        import sys
        import types

        embeddings_module._MODEL_CACHE.clear()
        built = {}

        class FakeHFEmbeddings:
            def __init__(self, model_name, model_kwargs=None):
                built["model_name"] = model_name
                built["model_kwargs"] = model_kwargs

        fake_module = types.ModuleType("langchain_huggingface")
        fake_module.HuggingFaceEmbeddings = FakeHFEmbeddings
        monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_module)

        build_embeddings_model("huggingface_embed:sentence-transformers/all-MiniLM-L6-v2")
        assert built["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert built["model_kwargs"] == {}

    def test_nomic_model_gets_trust_remote_code(self, monkeypatch):
        # nomic-ai/nomic-embed-text-v1.5 ships a custom modeling file and
        # requires trust_remote_code=True to load — every other model must
        # NOT get it, since blanket-trusting remote code is otherwise unsafe.
        import sys
        import types

        embeddings_module._MODEL_CACHE.clear()
        built = {}

        class FakeHFEmbeddings:
            def __init__(self, model_name, model_kwargs=None):
                built["model_name"] = model_name
                built["model_kwargs"] = model_kwargs

        fake_module = types.ModuleType("langchain_huggingface")
        fake_module.HuggingFaceEmbeddings = FakeHFEmbeddings
        monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_module)

        build_embeddings_model("huggingface_embed:nomic-ai/nomic-embed-text-v1.5")
        assert built["model_name"] == "nomic-ai/nomic-embed-text-v1.5"
        assert built["model_kwargs"] == {"trust_remote_code": True}

    def test_model_is_built_once_and_cached(self, monkeypatch):
        # The model load probes the HuggingFace Hub every construction, so
        # build_embeddings_model must memoize per model_id — one process-wide
        # load, not one per embed_text call (which is once per exemplar during
        # a catalog sync). Assert repeated calls reuse the same instance and
        # construct the underlying client exactly once.
        import sys
        import types

        embeddings_module._MODEL_CACHE.clear()
        construct_count = 0

        class FakeHFEmbeddings:
            def __init__(self, model_name, model_kwargs=None):
                nonlocal construct_count
                construct_count += 1

        fake_module = types.ModuleType("langchain_huggingface")
        fake_module.HuggingFaceEmbeddings = FakeHFEmbeddings
        monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_module)

        model_id = "huggingface_embed:sentence-transformers/all-MiniLM-L6-v2"
        first = build_embeddings_model(model_id)
        second = build_embeddings_model(model_id)
        assert first is second
        assert construct_count == 1


async def test_embed_text_returns_vector_on_success(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0, 2.0, 3.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model="huggingface_embed:all-MiniLM-L6-v2")
    assert result == [1.0, 2.0, 3.0]
    assert fake.calls == 1


async def test_embed_text_returns_none_when_the_model_fails(monkeypatch):
    fake = FakeEmbeddingsClient(exc=RuntimeError("boom"))
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model="huggingface_embed:all-MiniLM-L6-v2")
    assert result is None


async def test_a_failed_model_is_not_retried_against_another(monkeypatch):
    # There is deliberately no fallback chain: an embedding is only ever
    # compared against vectors a previous run stored, so a second model would
    # score the query against an index it didn't build — silently, since a
    # mismatched space still returns ranked results. One attempt, then None.
    built = []

    def _build(model_id):
        built.append(model_id)
        raise RuntimeError("boom")

    monkeypatch.setattr(embeddings_module, "build_embeddings_model", _build)
    assert await embed_text("hello", model="huggingface_embed:bad-model") is None
    assert built == ["huggingface_embed:bad-model"]


async def test_embed_text_returns_none_when_embeddings_are_disabled(monkeypatch):
    # An empty EMBEDDING_MODEL disables embeddings outright — tool routing then
    # degrades to search_documents-only rather than erroring per call.
    def _never_called(model_id):
        pytest.fail("no model must be built when embeddings are disabled")

    monkeypatch.setattr(embeddings_module, "build_embeddings_model", _never_called)
    assert await embed_text("hello", model="") is None


async def test_prewarm_builds_the_model_and_reports_available(monkeypatch):
    # Pre-warm must load the model once (populating the cache) so the first
    # real request doesn't pay the blocking construction cost, and report True
    # when an embedding is available.
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    ok = await prewarm_embeddings(model="huggingface_embed:all-MiniLM-L6-v2")
    assert ok is True
    assert fake.calls == 1


async def test_prewarm_reports_unavailable_without_raising(monkeypatch):
    # No embedding backend (extra not installed / every model fails) must
    # degrade to False, never raise — startup must not break on it.
    fake = FakeEmbeddingsClient(exc=RuntimeError("no huggingface extra"))
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    ok = await prewarm_embeddings(model="huggingface_embed:all-MiniLM-L6-v2")
    assert ok is False


async def test_embed_text_prefixes_nomic_document_text(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text(
        "chunk body",
        model="huggingface_embed:nomic-ai/nomic-embed-text-v1.5",
        is_query=False,
    )
    assert fake.texts == ["search_document: chunk body"]


async def test_embed_text_prefixes_nomic_query_text(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text(
        "what is x", model="huggingface_embed:nomic-ai/nomic-embed-text-v1.5", is_query=True
    )
    assert fake.texts == ["search_query: what is x"]


async def test_embed_text_does_not_prefix_non_nomic_models(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text("chunk body", model="huggingface_embed:BAAI/bge-m3", is_query=False)
    assert fake.texts == ["chunk body"]


async def test_embed_text_uses_settings_default_model_when_none_passed(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[5.0])
    seen_model_ids = []

    def _build(model_id):
        seen_model_ids.append(model_id)
        return fake

    monkeypatch.setattr(embeddings_module, "build_embeddings_model", _build)
    result = await embed_text("hello")
    assert result == [5.0]
    assert seen_model_ids == [
        Provider.HUGGINGFACE_EMBED.model_id("sentence-transformers/all-MiniLM-L6-v2")
    ]


class TestConcurrencySafety:
    """The cached client wraps one in-process model whose forward pass isn't
    thread-safe (nomic-embed-text-v1.5 caches rotary embeddings by sequence
    length on the module). Callers embed concurrently by design —
    `retrieval.pipeline` gathers every channel in one `asyncio.gather` — and
    `embed_text` swallows failures, so an unguarded race shows up as a silently
    empty retrieval channel rather than an error. These pin the serialization."""

    async def test_concurrent_calls_never_overlap_inside_the_model(self, monkeypatch):
        import asyncio

        overlapping = False
        depth = 0

        class ReentrancyDetectingClient:
            def embed_query(self, text: str) -> list[float]:
                nonlocal overlapping, depth
                depth += 1
                if depth > 1:
                    overlapping = True
                # Yield the GIL so a racing thread would interleave here if the
                # lock weren't held.
                time.sleep(0.01)
                depth -= 1
                return [float(len(text))]

        client = ReentrancyDetectingClient()
        monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: client)

        results = await asyncio.gather(
            *(embed_text(f"query {'x' * i}", model="huggingface_embed:m") for i in range(8))
        )

        assert overlapping is False  # never two threads inside the model at once
        assert all(r is not None for r in results)  # and none raced into a failure

    async def test_distinct_models_do_not_block_each_other(self, monkeypatch):
        # The lock is per model id, not global: two different models are
        # independent objects and serializing across them would be needless.
        clients = {
            "huggingface_embed:a": FakeEmbeddingsClient(vector=[1.0]),
            "huggingface_embed:b": FakeEmbeddingsClient(vector=[2.0]),
        }
        monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda mid: clients[mid])

        a = await embed_text("x", model="huggingface_embed:a")
        b = await embed_text("y", model="huggingface_embed:b")

        assert (a, b) == ([1.0], [2.0])
        assert (
            embeddings_module._MODEL_LOCKS["huggingface_embed:a"]
            is not (embeddings_module._MODEL_LOCKS["huggingface_embed:b"])
        )
