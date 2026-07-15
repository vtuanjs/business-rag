"""Redis client for the gateway's chat-reply cache. Mirrors
`storages.rustfs.session`'s shape: a cached, cheap-to-hold long-lived client
(connection-pooled internally, unlike the S3 client, so it's safe to reuse
directly rather than opened fresh per call)."""

from functools import lru_cache

from redis.asyncio import Redis

from storages.redis.settings import get_redis_settings


@lru_cache
def get_redis_client() -> Redis:
    return Redis.from_url(get_redis_settings().url)


@lru_cache
def get_chat_cache_redis_client() -> Redis:
    """A client pinned to `RedisSettings.chat_cache_db`, distinct from
    `get_redis_client()`'s db — so `RedisChatCacheStore.clear_all()` can
    FLUSHDB without touching circuit-breaker state or anything else sharing
    the same Redis instance."""
    settings = get_redis_settings()
    return Redis.from_url(settings.url, db=settings.chat_cache_db)
