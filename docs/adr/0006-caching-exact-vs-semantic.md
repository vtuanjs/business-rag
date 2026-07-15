# 0006 — Two caches: exact-match vs. semantic

## Context

Model calls are expensive. Two kinds of reuse are possible: identical repeat calls, and semantically similar questions. They have different safety profiles.

## Decision

Both implement the `KVCache` protocol (`ai_gateway/cache.py`).

- **Exact-match** (`RedisChatCacheStore`) — wired into `get_gateway()`'s default cache slot when `REDIS_URL` is set. `AIGateway.chat` consults it before the fallback loop and populates it on success, for plain-text **and** schema calls — but **never** for `tools`/`thinking` calls, whose behavior isn't captured by the cache key (messages, chain, temperature, schema). TTL-bounded (`REDIS_CHAT_CACHE_TTL_SECONDS`). Best for `solution`/`hint` (plausible exact repeats); least useful for `chat` (personalized by history).
- **Semantic** (`SemanticCache`) — embeds the query, serves a stored reply above `similarity_threshold`. **Schema calls only** — a plain-text reply has no reliable round-trip shape, and two similar questions may legitimately deserve different free-text phrasing. Riskier than exact-match, so it's **not** in the default slot; used standalone (Escalation) with `.get()`/`.set()` around one `BaseModule.run()`-shaped call.

## Consequences

- The semantic cache reaches persistence through an injected `EmbeddingCacheStore` Protocol — `ai_gateway/cache.py` defines the Protocol only; `PostgresEmbeddingCacheStore` is built above `ai_gateway` and injected, so this adds no new `ai_gateway`→`storages` import (cf. [ADR 0004](0004-standalone-packages-import-direction.md)).
- A cache hit never reaches the fallback loop, so it's invisible to tracers unless surfaced explicitly — hence the dedicated `on_cache_hit` tracer event (grep `"event": "cache_hit"`).
- `save`'s optional `source_ref` is an opaque caller id `delete_by_ref` can later invalidate by — how promoting an escalation retires a stale answer ([ADR 0003](0003-escalation-audit-vs-cache-split.md)).
