"""Redis-backed implementations of `storages.interface.ChatCacheStore` and
`storages.interface.CircuitBreakerStore` — the sibling package to
`storages.postgres`/`storages.rustfs`, following the same "one package per
backend" split. Everything Redis-specific (the client session, connection
settings, the concrete store classes) lives here so a different cache
backend would be a sibling package next to this one, never touching
`storages.interface`."""

from storages.redis.session import get_chat_cache_redis_client, get_redis_client
from storages.redis.settings import RedisSettings, get_redis_settings
from storages.redis.store import KVCacheEntry, RedisChatCacheStore, RedisCircuitBreakerStore

__all__ = [
    "KVCacheEntry",
    "RedisChatCacheStore",
    "RedisCircuitBreakerStore",
    "RedisSettings",
    "get_chat_cache_redis_client",
    "get_redis_client",
    "get_redis_settings",
]
