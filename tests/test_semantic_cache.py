"""Tests for `ai_gateway.cache.SemanticCache` against a fake
`EmbeddingCacheStore` backend — no real DB, no network. The one concrete
backend, `storages.postgres.PostgresEmbeddingCacheStore`, is tested
separately in `tests/test_postgres_embedding_cache_store.py`."""

from pydantic import BaseModel

import ai_gateway.cache as cache_module
from ai_gateway.cache import SemanticCache


class _Reply(BaseModel):
    answer: str


def _found(
    payload: dict,
    *,
    entry_id: str = "entry-1",
    similarity: float = 0.99,
    source_ref=None,
    question=None,
):
    return {
        "payload": payload,
        "entry_id": entry_id,
        "similarity": similarity,
        "source_ref": source_ref,
        "question": question,
    }


class FakeBackend:
    def __init__(self, hit: dict | None = None):
        self.hit = hit
        self.find_calls: list[dict] = []
        self.save_calls: list[dict] = []

    async def find_similar(self, *, namespace, embedding, threshold):
        self.find_calls.append(
            {"namespace": namespace, "embedding": embedding, "threshold": threshold}
        )
        return self.hit

    async def save(self, *, namespace, embedding, payload, source_ref=None, question=None):
        self.save_calls.append(
            {
                "namespace": namespace,
                "embedding": embedding,
                "payload": payload,
                "source_ref": source_ref,
                "question": question,
            }
        )


def _patch_embed(monkeypatch, vector):
    async def _embed(text, model_chain=None):
        return vector

    monkeypatch.setattr(cache_module, "embed_text", _embed)


async def test_get_returns_none_without_a_backend(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    cache = SemanticCache()
    assert await cache.get("q", model_chain=[], temperature=0.0, schema=_Reply) is None


async def test_get_returns_none_for_plain_text_calls(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend(hit=_found({"answer": "42"}))
    cache = SemanticCache(backend=backend)

    assert await cache.get("q", model_chain=[], temperature=0.0, schema=None) is None
    assert backend.find_calls == []


async def test_get_returns_none_when_embedding_unavailable(monkeypatch):
    _patch_embed(monkeypatch, None)
    backend = FakeBackend(hit=_found({"answer": "42"}))
    cache = SemanticCache(backend=backend)

    assert await cache.get("q", model_chain=[], temperature=0.0, schema=_Reply) is None
    assert backend.find_calls == []


async def test_get_validates_backend_payload_into_schema(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend(
        hit=_found(
            {"answer": "42"},
            entry_id="entry-7",
            similarity=0.97,
            source_ref="ref-1",
            question="what is 2+2?",
        )
    )
    cache = SemanticCache(backend=backend, threshold=0.9)

    result = await cache.get("q", model_chain=[], temperature=0.0, schema=_Reply)

    assert result == _Reply(answer="42")
    assert backend.find_calls == [
        {"namespace": "_Reply", "embedding": [1.0, 0.0], "threshold": 0.9}
    ]
    assert cache.last_match is not None
    assert cache.last_match.entry_id == "entry-7"
    assert cache.last_match.similarity == 0.97
    assert cache.last_match.source_ref == "ref-1"
    assert cache.last_match.question == "what is 2+2?"


async def test_get_resets_last_match_on_a_miss(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend(hit=None)
    cache = SemanticCache(backend=backend)
    cache.last_match = None

    assert await cache.get("q", model_chain=[], temperature=0.0, schema=_Reply) is None
    assert cache.last_match is None


async def test_set_stores_reply_dump_under_schema_namespace(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend()
    cache = SemanticCache(backend=backend)

    await cache.set(
        "q",
        _Reply(answer="42"),
        model_chain=[],
        temperature=0.0,
        schema=_Reply,
        source_ref="escalation-1",
    )

    assert backend.save_calls == [
        {
            "namespace": "_Reply",
            "embedding": [1.0, 0.0],
            "payload": {"answer": "42"},
            "source_ref": "escalation-1",
            "question": None,
        }
    ]


async def test_get_and_set_honor_an_explicit_namespace_override(monkeypatch):
    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend(hit=_found({"answer": "42"}))
    cache = SemanticCache(backend=backend, threshold=0.9)

    result = await cache.get(
        "q", model_chain=[], temperature=0.0, schema=_Reply, namespace="_Reply:custom"
    )
    await cache.set(
        "q",
        _Reply(answer="42"),
        model_chain=[],
        temperature=0.0,
        schema=_Reply,
        namespace="_Reply:custom",
    )

    assert result == _Reply(answer="42")
    assert backend.find_calls[0]["namespace"] == "_Reply:custom"
    assert backend.save_calls[0]["namespace"] == "_Reply:custom"


async def test_set_is_a_noop_for_non_basemodel_replies(monkeypatch):
    from langchain_core.messages import AIMessage

    _patch_embed(monkeypatch, [1.0, 0.0])
    backend = FakeBackend()
    cache = SemanticCache(backend=backend)

    await cache.set("q", AIMessage(content="hi"), model_chain=[], temperature=0.0, schema=_Reply)

    assert backend.save_calls == []
