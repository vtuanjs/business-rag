"""Tests for storages.redis.store.RedisChatCacheStore/RedisCircuitBreakerStore
and the storages.providers.get_chat_cache_store/get_circuit_breaker_store
opt-in wiring — a FakeRedisClient stands in for redis.asyncio.Redis, same
"no real network" rule as FakeObjectStore does for RustFS in
tests/conftest.py."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from storages.redis.store import RedisChatCacheStore, RedisCircuitBreakerStore


class _DummySchema(BaseModel):
    answer: str


class FakeRedisClient:
    def __init__(self):
        self._data: dict[str, bytes] = {}
        self.set_calls: list[tuple[str, int | None]] = []

    async def get(self, key: str) -> bytes | None:
        return self._data.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        self._data[key] = value.encode() if isinstance(value, str) else value
        self.set_calls.append((key, ex))

    async def scan(self, cursor: int, *, match: str, count: int):
        # Single-pass fake: ignores `cursor`/`count` pagination and always
        # returns every matching key with a terminal cursor of 0 — enough to
        # exercise `list_entries`/`clear_all` without reimplementing Redis's
        # real cursor semantics.
        prefix = match.rstrip("*")
        return 0, [k for k in self._data if k.startswith(prefix)]

    async def ttl(self, key: str) -> int:
        return -1 if key in self._data else -2

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self._data:
                del self._data[key]
                deleted += 1
        return deleted

    async def dbsize(self) -> int:
        return len(self._data)

    async def flushdb(self) -> None:
        self._data.clear()


async def test_miss_on_empty_cache():
    store = RedisChatCacheStore(FakeRedisClient(), ttl_seconds=60)
    result = await store.get("hi", model_chain=["openai:gpt-4o-mini"], temperature=0.0)
    assert result is None


async def test_text_reply_round_trips():
    store = RedisChatCacheStore(FakeRedisClient(), ttl_seconds=60)
    await store.set(
        "hi", AIMessage(content="hello"), model_chain=["openai:gpt-4o-mini"], temperature=0.0
    )
    result = await store.get("hi", model_chain=["openai:gpt-4o-mini"], temperature=0.0)
    assert isinstance(result, AIMessage)
    assert result.content == "hello"


async def test_schema_reply_round_trips():
    store = RedisChatCacheStore(FakeRedisClient(), ttl_seconds=60)
    reply = _DummySchema(answer="42")
    await store.set(
        "hi",
        reply,
        model_chain=["openai:gpt-4o-mini"],
        temperature=0.0,
        schema=_DummySchema,
    )
    result = await store.get(
        "hi", model_chain=["openai:gpt-4o-mini"], temperature=0.0, schema=_DummySchema
    )
    assert result == reply


async def test_different_schema_is_a_cache_miss():
    class OtherSchema(BaseModel):
        value: int

    store = RedisChatCacheStore(FakeRedisClient(), ttl_seconds=60)
    await store.set(
        "hi",
        _DummySchema(answer="42"),
        model_chain=["openai:gpt-4o-mini"],
        temperature=0.0,
        schema=_DummySchema,
    )
    result = await store.get(
        "hi", model_chain=["openai:gpt-4o-mini"], temperature=0.0, schema=OtherSchema
    )
    assert result is None


async def test_message_list_and_str_are_distinct_keys():
    client = FakeRedisClient()
    store = RedisChatCacheStore(client, ttl_seconds=60)
    await store.set("hi", AIMessage(content="a"), model_chain=["m"], temperature=0.0)
    await store.set(
        [SystemMessage(content="sys"), HumanMessage(content="hi")],
        AIMessage(content="b"),
        model_chain=["m"],
        temperature=0.0,
    )
    assert len(client._data) == 2


async def test_ttl_is_passed_to_the_client():
    client = FakeRedisClient()
    store = RedisChatCacheStore(client, ttl_seconds=123)
    await store.set("hi", AIMessage(content="a"), model_chain=["m"], temperature=0.0)
    assert client.set_calls[0][1] == 123


def test_get_chat_cache_redis_client_uses_dedicated_db(monkeypatch):
    from redis import asyncio as redis_asyncio

    from storages.redis import session as redis_session
    from storages.redis.settings import RedisSettings

    redis_session.get_chat_cache_redis_client.cache_clear()
    calls: list[tuple[str, int]] = []

    def fake_from_url(url: str, *, db: int) -> object:
        calls.append((url, db))
        return object()

    monkeypatch.setattr(
        redis_session,
        "get_redis_settings",
        lambda: RedisSettings(_env_file=None, url="redis://localhost:6380/0", chat_cache_db=3),
    )
    monkeypatch.setattr(redis_asyncio.Redis, "from_url", staticmethod(fake_from_url))

    redis_session.get_chat_cache_redis_client()

    assert calls == [("redis://localhost:6380/0", 3)]
    redis_session.get_chat_cache_redis_client.cache_clear()


def test_get_chat_cache_store_disabled_without_url(monkeypatch):
    from storages import providers
    from storages.redis.settings import RedisSettings

    # _env_file=None so a developer's real .env never leaks into this
    # assertion; url/circuit_redis_management also pinned explicitly since
    # pydantic-settings still reads real process env vars (REDIS_URL,
    # CIRCUIT_REDIS_MANAGEMENT) regardless of _env_file — that only disables
    # loading a .env file, not env var lookups.
    monkeypatch.setattr(
        providers,
        "get_redis_settings",
        lambda: RedisSettings(_env_file=None, url="", circuit_redis_management=False),
    )
    assert providers.get_chat_cache_store() is None


def test_get_chat_cache_store_enabled_with_url(monkeypatch):
    from storages import providers
    from storages.redis.settings import RedisSettings
    from storages.redis.store import RedisChatCacheStore

    monkeypatch.setattr(
        providers,
        "get_redis_settings",
        lambda: RedisSettings(
            _env_file=None, url="redis://localhost:6380/0", circuit_redis_management=False
        ),
    )
    monkeypatch.setattr(providers, "get_chat_cache_redis_client", lambda: FakeRedisClient())
    store = providers.get_chat_cache_store()
    assert isinstance(store, RedisChatCacheStore)


async def test_list_entries_returns_readable_previews():
    client = FakeRedisClient()
    store = RedisChatCacheStore(client, ttl_seconds=60)
    await store.set("hi", AIMessage(content="hello"), model_chain=["m"], temperature=0.0)

    entries, next_cursor = await store.list_entries(cursor=0, count=10)

    assert next_cursor == 0
    assert len(entries) == 1
    assert entries[0].key.startswith("chat_cache:")
    assert entries[0].value_preview == "hello"
    assert entries[0].ttl_seconds is None  # FakeRedisClient.ttl reports "no expiry"


async def test_list_entries_ignores_non_kv_cache_keys():
    client = FakeRedisClient()
    client._data["circuit_breaker:openai:gpt-4o-mini"] = b'{"state": "open"}'
    store = RedisChatCacheStore(client, ttl_seconds=60)
    await store.set("hi", AIMessage(content="hello"), model_chain=["m"], temperature=0.0)

    entries, _ = await store.list_entries(cursor=0, count=10)

    assert len(entries) == 1
    assert entries[0].key.startswith("chat_cache:")


async def test_delete_entry_removes_key_and_reports_existence():
    client = FakeRedisClient()
    store = RedisChatCacheStore(client, ttl_seconds=60)
    await store.set("hi", AIMessage(content="hello"), model_chain=["m"], temperature=0.0)
    entries, _ = await store.list_entries(cursor=0, count=10)
    key = entries[0].key

    assert await store.delete_entry(key) is True
    assert await store.delete_entry(key) is False
    assert await store.get("hi", model_chain=["m"], temperature=0.0) is None


async def test_clear_all_flushes_the_dedicated_db():
    # RedisChatCacheStore.clear_all() FLUSHDBs unconditionally — safe only
    # because storages.providers wires it to a client scoped to its own db
    # (get_chat_cache_redis_client), never the client circuit-breaker state
    # shares. So this fake models that isolation: one client, all keys are
    # cache entries.
    client = FakeRedisClient()
    store = RedisChatCacheStore(client, ttl_seconds=60)
    await store.set("hi", AIMessage(content="a"), model_chain=["m"], temperature=0.0)
    await store.set("bye", AIMessage(content="b"), model_chain=["m"], temperature=0.0)

    deleted = await store.clear_all()

    assert deleted == 2
    entries, _ = await store.list_entries(cursor=0, count=10)
    assert entries == []


async def test_circuit_breaker_miss_when_never_set():
    store = RedisCircuitBreakerStore(FakeRedisClient())
    assert await store.get("openai:gpt-4o-mini") is None


async def test_circuit_breaker_state_round_trips():
    store = RedisCircuitBreakerStore(FakeRedisClient())
    snapshot = {"state": "open", "failure_count": 0, "opened_at": 123.0}
    await store.set("openai:gpt-4o-mini", snapshot)
    assert await store.get("openai:gpt-4o-mini") == snapshot


async def test_circuit_breaker_keys_are_scoped_per_model():
    client = FakeRedisClient()
    store = RedisCircuitBreakerStore(client)
    await store.set("openai:gpt-4o-mini", {"state": "open", "failure_count": 0, "opened_at": 1.0})
    await store.set(
        "anthropic:claude-haiku-4-5", {"state": "closed", "failure_count": 0, "opened_at": 0.0}
    )
    assert len(client._data) == 2


def test_get_circuit_breaker_store_disabled_by_default(monkeypatch):
    from storages import providers
    from storages.redis.settings import RedisSettings

    # Even with REDIS_URL set, circuit-breaker persistence stays off unless
    # CIRCUIT_REDIS_MANAGEMENT is also set — a separate toggle from the
    # chat-reply cache's REDIS_URL gate. circuit_redis_management is pinned
    # explicitly (not left to the RedisSettings default) since
    # pydantic-settings reads the real CIRCUIT_REDIS_MANAGEMENT env var
    # regardless of _env_file=None, which only disables loading a .env file.
    monkeypatch.setattr(
        providers,
        "get_redis_settings",
        lambda: RedisSettings(
            _env_file=None, url="redis://localhost:6380/0", circuit_redis_management=False
        ),
    )
    assert providers.get_circuit_breaker_store() is None


def test_get_circuit_breaker_store_enabled_with_flag(monkeypatch):
    from storages import providers
    from storages.redis.settings import RedisSettings

    monkeypatch.setattr(
        providers,
        "get_redis_settings",
        lambda: RedisSettings(
            _env_file=None, url="redis://localhost:6380/0", circuit_redis_management=True
        ),
    )
    monkeypatch.setattr(providers, "get_redis_client", lambda: FakeRedisClient())
    store = providers.get_circuit_breaker_store()
    assert isinstance(store, RedisCircuitBreakerStore)
