"""Tests for ai_gateway.embeddings — no real provider/network, everything
stubbed by monkeypatching `build_embeddings_model`."""

import time

import pytest

from ai_gateway import embeddings as embeddings_module
from ai_gateway.embeddings import build_embeddings_model, embed_text, prewarm_embeddings
from ai_gateway.providers import Provider
from ai_gateway.settings import Settings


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
        settings = Settings(_env_file=None)
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            build_embeddings_model(settings, "openai:text-embedding-3-small")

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

        settings = Settings(_env_file=None)
        build_embeddings_model(settings, "huggingface_embed:sentence-transformers/all-MiniLM-L6-v2")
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

        settings = Settings(_env_file=None)
        build_embeddings_model(settings, "huggingface_embed:nomic-ai/nomic-embed-text-v1.5")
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

        settings = Settings(_env_file=None)
        model_id = "huggingface_embed:sentence-transformers/all-MiniLM-L6-v2"
        first = build_embeddings_model(settings, model_id)
        second = build_embeddings_model(settings, model_id)
        assert first is second
        assert construct_count == 1


async def test_embed_text_returns_vector_on_success(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0, 2.0, 3.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model_chain=["huggingface_embed:all-MiniLM-L6-v2"])
    assert result == [1.0, 2.0, 3.0]
    assert fake.calls == 1


async def test_embed_text_returns_none_when_every_model_fails(monkeypatch):
    fake = FakeEmbeddingsClient(exc=RuntimeError("boom"))
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    result = await embed_text("hello", model_chain=["huggingface_embed:all-MiniLM-L6-v2"])
    assert result is None


async def test_embed_text_falls_through_the_chain(monkeypatch):
    good = FakeEmbeddingsClient(vector=[9.0])
    bad = FakeEmbeddingsClient(exc=RuntimeError("boom"))
    clients = {"huggingface_embed:bad-model": bad, "huggingface_embed:all-MiniLM-L6-v2": good}
    monkeypatch.setattr(
        embeddings_module, "build_embeddings_model", lambda settings, model_id: clients[model_id]
    )
    result = await embed_text(
        "hello", model_chain=["huggingface_embed:bad-model", "huggingface_embed:all-MiniLM-L6-v2"]
    )
    assert result == [9.0]
    assert bad.calls == 1
    assert good.calls == 1


async def test_prewarm_builds_the_model_and_reports_available(monkeypatch):
    # Pre-warm must load the model once (populating the cache) so the first
    # real request doesn't pay the blocking construction cost, and report True
    # when an embedding is available.
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    ok = await prewarm_embeddings(model_chain=["huggingface_embed:all-MiniLM-L6-v2"])
    assert ok is True
    assert fake.calls == 1


async def test_prewarm_reports_unavailable_without_raising(monkeypatch):
    # No embedding backend (extra not installed / every model fails) must
    # degrade to False, never raise — startup must not break on it.
    fake = FakeEmbeddingsClient(exc=RuntimeError("no huggingface extra"))
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    ok = await prewarm_embeddings(model_chain=["huggingface_embed:all-MiniLM-L6-v2"])
    assert ok is False


async def test_embed_text_prefixes_nomic_document_text(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text(
        "chunk body",
        model_chain=["huggingface_embed:nomic-ai/nomic-embed-text-v1.5"],
        is_query=False,
    )
    assert fake.texts == ["search_document: chunk body"]


async def test_embed_text_prefixes_nomic_query_text(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text(
        "what is x", model_chain=["huggingface_embed:nomic-ai/nomic-embed-text-v1.5"], is_query=True
    )
    assert fake.texts == ["search_query: what is x"]


async def test_embed_text_does_not_prefix_non_nomic_models(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[1.0])
    monkeypatch.setattr(embeddings_module, "build_embeddings_model", lambda *a, **k: fake)
    await embed_text("chunk body", model_chain=["huggingface_embed:BAAI/bge-m3"], is_query=False)
    assert fake.texts == ["chunk body"]


async def test_embed_text_uses_settings_default_chain_when_none_passed(monkeypatch):
    fake = FakeEmbeddingsClient(vector=[5.0])
    seen_model_ids = []

    def _build(settings, model_id):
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
            *(embed_text(f"query {'x' * i}", model_chain=["huggingface_embed:m"]) for i in range(8))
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
        monkeypatch.setattr(
            embeddings_module, "build_embeddings_model", lambda settings, mid: clients[mid]
        )

        a = await embed_text("x", model_chain=["huggingface_embed:a"])
        b = await embed_text("y", model_chain=["huggingface_embed:b"])

        assert (a, b) == ([1.0], [2.0])
        assert (
            embeddings_module._MODEL_LOCKS["huggingface_embed:a"]
            is not (embeddings_module._MODEL_LOCKS["huggingface_embed:b"])
        )


class TestOllamaProvider:
    """An `ollama:` id embeds against an Ollama server (`OllamaEmbeddings`)
    instead of loading sentence-transformers in-process — the RAG embedding
    offload path. Uses the async client and skips the in-process lock; the
    nomic prefix still applies across packagings."""

    def test_builds_ollama_embeddings_with_base_url(self, monkeypatch):
        import sys
        import types

        embeddings_module._MODEL_CACHE.clear()
        built = {}

        class FakeOllamaEmbeddings:
            def __init__(self, model, base_url, validate_model_on_init):
                built.update(model=model, base_url=base_url, validate=validate_model_on_init)

        fake_module = types.ModuleType("langchain_ollama")
        fake_module.OllamaEmbeddings = FakeOllamaEmbeddings
        monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)

        settings = Settings(_env_file=None, ollama_embed_base_url="http://ollama:11434")
        build_embeddings_model(settings, "ollama:nomic-embed-text")
        assert built == {
            "model": "nomic-embed-text",
            "base_url": "http://ollama:11434",
            "validate": False,
        }

    def test_is_nomic_across_packagings(self):
        assert embeddings_module._is_nomic("nomic-ai/nomic-embed-text-v1.5")
        assert embeddings_module._is_nomic("nomic-embed-text")
        assert embeddings_module._is_nomic("nomic-embed-text:v1.5")
        assert not embeddings_module._is_nomic("BAAI/bge-m3")

    async def test_uses_async_client_and_applies_query_prefix(self, monkeypatch):
        calls = []

        class FakeOllamaClient:
            async def aembed_query(self, text):
                calls.append(text)
                return [0.5, 0.6]

            def embed_query(self, text):  # the locked in-process path must not run
                pytest.fail("ollama path must use the async client, not the locked sync path")

        monkeypatch.setattr(
            embeddings_module, "build_embeddings_model", lambda *a, **k: FakeOllamaClient()
        )
        result = await embed_text(
            "what is x", model_chain=["ollama:nomic-embed-text"], is_query=True
        )
        assert result == [0.5, 0.6]
        # nomic prefix applied even though the id is the Ollama tag, not the HF id
        assert calls == ["search_query: what is x"]

    async def test_applies_document_prefix_on_ingest(self, monkeypatch):
        calls = []

        class FakeOllamaClient:
            async def aembed_query(self, text):
                calls.append(text)
                return [0.1]

        monkeypatch.setattr(
            embeddings_module, "build_embeddings_model", lambda *a, **k: FakeOllamaClient()
        )
        await embed_text("chunk body", model_chain=["ollama:nomic-embed-text:v1.5"], is_query=False)
        assert calls == ["search_document: chunk body"]
