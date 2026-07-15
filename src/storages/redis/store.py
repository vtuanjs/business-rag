"""Redis-backed implementations of `storages.interface.ChatCacheStore` and
`storages.interface.CircuitBreakerStore`. Both depend on an injected `Redis`
client — never construct their own, same DI rule as
`storages.postgres.store`/`storages.rustfs.store`.

`RedisChatCacheStore` is exact-match only: the key is a hash of the full
call shape (messages, model_chain, temperature, output schema), so a hit
means "this exact call was already answered" — no similarity matching, no
risk of serving a plausible-but-wrong answer for a slightly different
question."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel
from redis.asyncio import Redis

# The stored payload's `kind` discriminator: a plain-text `AIMessage` reply vs
# a structured (schema) reply, which round-trip back differently in `get`.
_KIND_TEXT = "text"
_KIND_SCHEMA = "schema"

# Truncation length for `KVCacheEntry.value_preview` — admin browsing only,
# never round-tripped back into `get`.
_VALUE_PREVIEW_MAX_CHARS = 500


@dataclass
class KVCacheEntry:
    """One `RedisChatCacheStore` entry as browsed from `/admin` — `key` is
    the opaque content-hash cache key; `value_preview` is the decoded,
    truncated cached reply (readable, unlike the key) and `ttl_seconds` is
    `None` when the backend reports no expiry set on the key."""

    key: str
    value_preview: str
    ttl_seconds: int | None


def _value_preview(raw: bytes | str) -> str:
    text = raw if isinstance(raw, str) else raw.decode(errors="replace")
    try:
        payload = json.loads(text)
    except ValueError:
        payload = text
    else:
        content = (
            payload.get("content") if payload.get("kind") == _KIND_TEXT else payload.get("data")
        )
        payload = content if content is not None else payload
    rendered = payload if isinstance(payload, str) else json.dumps(payload)
    return rendered[:_VALUE_PREVIEW_MAX_CHARS]


def _canonical_messages(messages: Sequence[BaseMessage] | str) -> str | list[dict[str, Any]]:
    if isinstance(messages, str):
        return messages
    return [{"type": type(m).__name__, "content": m.content} for m in messages]


def _cache_key(
    messages: Sequence[BaseMessage] | str,
    model_chain: Sequence[str],
    temperature: float,
    schema: type[BaseModel] | None,
) -> str:
    fingerprint = {
        "messages": _canonical_messages(messages),
        "model_chain": list(model_chain),
        "temperature": temperature,
        "schema": schema.__name__ if schema is not None else None,
    }
    digest = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True, default=str).encode()
    ).hexdigest()
    return f"chat_cache:{digest}"


class RedisChatCacheStore:
    """`client` must be scoped to a Redis db dedicated to this cache (see
    `storages.redis.get_chat_cache_redis_client`, pinned to
    `RedisSettings.chat_cache_db`) — `clear_all()` FLUSHDBs it wholesale, so a
    client shared with circuit-breaker state or anything else would lose that
    too."""

    def __init__(self, client: Redis, *, ttl_seconds: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> AIMessage | BaseModel | None:
        raw = await self._client.get(_cache_key(messages, model_chain, temperature, schema))
        if raw is None:
            return None
        payload = json.loads(raw)
        if payload["kind"] == _KIND_TEXT:
            return AIMessage(content=payload["content"])
        if schema is None:
            return None  # key collision guard: stored under a schema we no longer have
        return schema.model_validate(payload["data"])

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> None:
        if isinstance(reply, AIMessage):
            payload = {"kind": _KIND_TEXT, "content": reply.content}
        else:
            payload = {"kind": _KIND_SCHEMA, "data": reply.model_dump(mode="json")}
        key = _cache_key(messages, model_chain, temperature, schema)
        await self._client.set(key, json.dumps(payload), ex=self._ttl_seconds)

    async def list_entries(self, *, cursor: int, count: int) -> tuple[list[KVCacheEntry], int]:
        next_cursor, keys = await self._client.scan(cursor, match="chat_cache:*", count=count)
        entries = []
        for key in keys:
            raw, ttl = await asyncio.gather(self._client.get(key), self._client.ttl(key))
            if raw is None:
                continue
            entries.append(
                KVCacheEntry(
                    key=key if isinstance(key, str) else key.decode(),
                    value_preview=_value_preview(raw),
                    ttl_seconds=ttl if ttl is not None and ttl >= 0 else None,
                )
            )
        return entries, next_cursor

    async def delete_entry(self, key: str) -> bool:
        return bool(await self._client.delete(key))

    async def clear_all(self) -> int:
        """FLUSHDB, not SCAN+DELETE: with the dedicated db this client is
        scoped to, every key here is a cache entry, so a full-db flush is
        both correct and O(1) instead of O(keyspace size)."""
        count = await self._client.dbsize()
        await self._client.flushdb()
        return count


def _circuit_breaker_key(name: str) -> str:
    return f"circuit_breaker:{name}"


class RedisCircuitBreakerStore:
    """No TTL: the number of distinct model ids is small and bounded (one
    key per model in the configured chains), so a stale key from a model
    removed from config is negligible clutter, not worth expiring."""

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def get(self, name: str) -> dict[str, Any] | None:
        raw = await self._client.get(_circuit_breaker_key(name))
        if raw is None:
            return None
        return json.loads(raw)

    async def set(self, name: str, snapshot: dict[str, Any]) -> None:
        await self._client.set(_circuit_breaker_key(name), json.dumps(snapshot))
