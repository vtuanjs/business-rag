"""API tests for the `/admin/ai-gateway/*` surface (`api.admin`): circuit
breaker view/reset, KV cache list/delete/clear, semantic cache
list/get/delete/clear. Circuit breaker and KV cache routes talk to
`ai_gateway.gateway.get_gateway`/`storages.get_chat_cache_store` — plain
callables, not FastAPI `Depends`, so they're stubbed by monkeypatching the
names `api.admin` imported rather than via `app.dependency_overrides`.
Semantic cache routes go through the ordinary `Depends(get_session)` chain,
so they reuse the `db_session_factory` fixture like the escalation tests."""

import pytest

from ai_gateway.circuit_breaker import BreakerDetail
from storages.postgres.models import SemanticCacheEntry
from storages.redis.store import KVCacheEntry


class FakeGateway:
    def __init__(self, details: list[BreakerDetail]):
        self._details = {d.model_id: d for d in details}
        self.reset_calls: list[str] = []

    async def breaker_details(self, model_ids: list[str] | None = None) -> list[BreakerDetail]:
        return list(self._details.values())

    async def reset_breaker(self, model_id: str) -> bool:
        self.reset_calls.append(model_id)
        return model_id in self._details


class FakeKVCacheStore:
    def __init__(self):
        self.entries: dict[str, KVCacheEntry] = {}

    async def list_entries(self, *, cursor: int, count: int):
        items = list(self.entries.values())
        return items[cursor : cursor + count], 0

    async def delete_entry(self, key: str) -> bool:
        return self.entries.pop(key, None) is not None

    async def clear_all(self) -> int:
        n = len(self.entries)
        self.entries.clear()
        return n


@pytest.fixture
def fake_gateway(monkeypatch):
    gateway = FakeGateway(
        [
            BreakerDetail(
                model_id="openai:gpt-4o-mini",
                state="open",
                failure_count=0,
                window_calls=2,
                failure_rate=0.5,
                opened_at=123.0,
                recovery_seconds=30.0,
                retry_after_seconds=12.0,
            ),
            BreakerDetail(
                model_id="anthropic:claude-haiku-4-5",
                state="closed",
                failure_count=0,
                window_calls=2,
                failure_rate=0.5,
                opened_at=None,
                recovery_seconds=30.0,
                retry_after_seconds=None,
            ),
            BreakerDetail(
                model_id="openrouter:openai/gpt-4o",
                state="half_open",
                failure_count=0,
                window_calls=2,
                failure_rate=0.5,
                opened_at=456.0,
                recovery_seconds=1800.0,
                retry_after_seconds=None,
            ),
        ]
    )
    monkeypatch.setattr("api.admin.get_gateway", lambda: gateway)
    return gateway


@pytest.fixture
def fake_kv_cache_store(monkeypatch):
    store = FakeKVCacheStore()
    store.entries["chat_cache:abc"] = KVCacheEntry(
        key="chat_cache:abc", value_preview="hello", ttl_seconds=60
    )
    monkeypatch.setattr("api.admin.get_chat_cache_store", lambda: store)
    return store


async def _seed_semantic_entry(
    db_session_factory, *, namespace: str = "EscalationOutput", payload: dict | None = None
) -> str:
    async with db_session_factory() as session:
        row = SemanticCacheEntry(
            namespace=namespace, payload=payload or {"final_answer": "42"}, embedding=[1.0, 0.0]
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return row.id


class TestCircuitBreakers:
    async def test_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/ai-gateway/circuit-breakers", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_returns_details(self, client, admin_headers, fake_gateway):
        response = await client.get("/admin/ai-gateway/circuit-breakers", headers=admin_headers)
        assert response.status_code == 200
        items = {i["model_id"]: i for i in response.json()["items"]}
        assert items["openai:gpt-4o-mini"]["state"] == "open"
        assert items["anthropic:claude-haiku-4-5"]["opened_at"] is None

    async def test_reset_known_model_returns_204(self, client, admin_headers, fake_gateway):
        response = await client.post(
            "/admin/ai-gateway/circuit-breakers/openai:gpt-4o-mini/reset", headers=admin_headers
        )
        assert response.status_code == 204
        assert fake_gateway.reset_calls == ["openai:gpt-4o-mini"]

    async def test_reset_unknown_model_returns_404(self, client, admin_headers, fake_gateway):
        response = await client.post(
            "/admin/ai-gateway/circuit-breakers/no-such-model/reset", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_reset_model_id_containing_slash_returns_204(
        self, client, admin_headers, fake_gateway
    ):
        """Model ids embed the provider's own model name (e.g. OpenRouter's
        `openai/gpt-4o`), so the reset route must accept a `/` inside the
        path segment — matching the frontend's `encodeURIComponent`."""
        response = await client.post(
            "/admin/ai-gateway/circuit-breakers/openrouter%3Aopenai%2Fgpt-4o/reset",
            headers=admin_headers,
        )
        assert response.status_code == 204
        assert fake_gateway.reset_calls == ["openrouter:openai/gpt-4o"]


class TestKVCache:
    async def test_unconfigured_returns_503(self, client, admin_headers, monkeypatch):
        monkeypatch.setattr("api.admin.get_chat_cache_store", lambda: None)
        response = await client.get("/admin/ai-gateway/kv-cache", headers=admin_headers)
        assert response.status_code == 503

    async def test_list_returns_entries(self, client, admin_headers, fake_kv_cache_store):
        response = await client.get("/admin/ai-gateway/kv-cache", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert body["items"][0]["key"] == "chat_cache:abc"
        assert body["items"][0]["value_preview"] == "hello"

    async def test_delete_entry_returns_204_then_404(
        self, client, admin_headers, fake_kv_cache_store
    ):
        response = await client.delete(
            "/admin/ai-gateway/kv-cache/chat_cache:abc", headers=admin_headers
        )
        assert response.status_code == 204
        response = await client.delete(
            "/admin/ai-gateway/kv-cache/chat_cache:abc", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_clear_removes_everything(self, client, admin_headers, fake_kv_cache_store):
        response = await client.post("/admin/ai-gateway/kv-cache/clear", headers=admin_headers)
        assert response.status_code == 204
        assert fake_kv_cache_store.entries == {}


class TestSemanticCache:
    async def test_list_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_semantic_entry(db_session_factory)
        response = await client.get("/admin/ai-gateway/semantic-cache", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert body["has_more"] is False
        assert body["items"][0]["namespace"] == "EscalationOutput"
        assert "42" in body["items"][0]["payload_preview"]

    async def test_list_filters_by_namespace(self, client, admin_headers, db_session_factory):
        await _seed_semantic_entry(db_session_factory, namespace="EscalationOutput")
        await _seed_semantic_entry(db_session_factory, namespace="OtherSchema")
        response = await client.get(
            "/admin/ai-gateway/semantic-cache?namespace=OtherSchema", headers=admin_headers
        )
        body = response.json()
        assert [i["namespace"] for i in body["items"]] == ["OtherSchema"]

    async def test_get_detail_returns_full_payload(self, client, admin_headers, db_session_factory):
        entry_id = await _seed_semantic_entry(db_session_factory, payload={"final_answer": "42"})
        response = await client.get(
            f"/admin/ai-gateway/semantic-cache/{entry_id}", headers=admin_headers
        )
        assert response.status_code == 200
        assert response.json()["payload"] == {"final_answer": "42"}

    async def test_get_detail_404_for_unknown_id(self, client, admin_headers, db_session_factory):
        response = await client.get(
            "/admin/ai-gateway/semantic-cache/does-not-exist", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_delete_entry_then_404(self, client, admin_headers, db_session_factory):
        entry_id = await _seed_semantic_entry(db_session_factory)
        response = await client.delete(
            f"/admin/ai-gateway/semantic-cache/{entry_id}", headers=admin_headers
        )
        assert response.status_code == 204
        response = await client.delete(
            f"/admin/ai-gateway/semantic-cache/{entry_id}", headers=admin_headers
        )
        assert response.status_code == 404

    async def test_clear_scoped_to_namespace(self, client, admin_headers, db_session_factory):
        await _seed_semantic_entry(db_session_factory, namespace="EscalationOutput")
        await _seed_semantic_entry(db_session_factory, namespace="OtherSchema")
        response = await client.post(
            "/admin/ai-gateway/semantic-cache/clear?namespace=EscalationOutput",
            headers=admin_headers,
        )
        assert response.status_code == 204
        remaining = (
            await client.get("/admin/ai-gateway/semantic-cache", headers=admin_headers)
        ).json()
        assert [i["namespace"] for i in remaining["items"]] == ["OtherSchema"]
