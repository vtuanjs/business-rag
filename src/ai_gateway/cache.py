"""Reply caches for gateway calls.

One `KVCache` implementation lives here:

- `SemanticCache` — embeds the query (`ai_gateway.embeddings.embed_text`)
  and serves a stored reply when a prior query embedded above
  `similarity_threshold`. Only safe for `schema` (structured-output) calls:
  a plain `AIMessage`'s free-form text has no reliable round-trip shape,
  and two *similar* questions may legitimately deserve different free-text
  phrasing even when a structured answer would be identical — see `get`.
  Genuinely riskier than exact-match caching (a "similar" question isn't
  always the same question), so it's opt-in per caller rather than wired
  into `get_gateway()`'s default. Its lookup/save go through an injected
  `EmbeddingCacheStore` backend — this module only defines the Protocol;
  the one implementation, `storages.postgres.PostgresEmbeddingCacheStore`,
  lives in `storages` (built via `storages.providers.
  get_embedding_cache_store`), so `ai_gateway` stays free of any `storages`
  import here — see `tools.escalation.agent` for the one caller
  today.

There's a separate exact-match cache for plain-text/structured calls that
share literally everything (messages, model_chain, temperature, schema) —
see `ai_gateway.gateway.AIGateway.chat`'s `cacheable` check and
`storages.redis.RedisChatCacheStore`, the backend `get_gateway()` wires in
when `REDIS_URL` is set.

Integration point: `AIGateway` accepts an optional `KVCache` and consults it
at the top of `chat()` (before the fallback loop) and populates it on success.
It defaults to `None` (no cache), so wiring the parameter in is behavior-neutral.
`SemanticCache` isn't wired into `chat()`'s automatic cache slot yet — it's
also usable standalone, calling `.get()`/`.set()` directly around a single
`BaseModule.run()`-shaped call, which is how the escalation tool domain uses
it (a thinking-mode call, excluded from `chat()`'s own cache check).
"""

from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from ai_gateway.embeddings import embed_text


class KVCache(Protocol):
    """Contract every cache backend must satisfy. `schema` is the module's
    output type for structured calls (`None` for plain-text calls) — part of
    the cache key, since the same messages/model/temperature could be
    requested under different output schemas."""

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> AIMessage | BaseModel | None:
        """Return a cached reply, or None on miss."""
        ...

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> None: ...


def _extract_text(messages: Sequence[BaseMessage] | str) -> str:
    if isinstance(messages, str):
        return messages
    return "\n".join(str(m.content) for m in messages)


class EmbeddingCacheStore(Protocol):
    """Backend a `SemanticCache` persists/looks up embeddings+replies
    against. A separate, narrower Protocol from `KVCache` itself so a
    caller can supply any similarity-search backend (Postgres+pgvector,
    Redis vector search, ...) without `ai_gateway` importing `storages`
    directly — the caller (living above `ai_gateway`, already allowed to
    import `storages`) builds the adapter and injects it here."""

    async def find_similar(
        self, *, namespace: str, embedding: list[float], threshold: float
    ) -> dict[str, Any] | None:
        """Return `{"payload", "entry_id", "similarity", "source_ref",
        "question"}` for the closest match at/above `threshold`, or None on
        a miss. A plain dict, not a typed model, since this is the one
        Protocol boundary `ai_gateway` and `storages` share without either
        importing the other — `SemanticCache.get` is where it gets
        validated into `SemanticCacheMatch`."""
        ...

    async def save(
        self,
        *,
        namespace: str,
        embedding: list[float],
        payload: dict[str, Any],
        source_ref: str | None = None,
        question: str | None = None,
    ) -> None:
        """`source_ref` is an opaque id the caller may attach (e.g. so it
        can later invalidate this entry via a backend-specific
        `delete_by_ref`) — this Protocol doesn't interpret it itself.
        `question` is the original query stored alongside the payload so a
        cache hit can tell the model *which* prior question it's reusing an
        answer for — more context than the bare cached reply gives it."""
        ...


class SemanticCacheMatch(BaseModel):
    """Metadata about the entry a `SemanticCache.get` hit matched — kept
    separate from the returned `reply` (parsed into the caller's own
    schema) so a caller that wants to trace/log a hit (e.g.
    `tools.escalation.agent`) can inspect *which* prior entry answered the
    query and how close the match was, without `SemanticCache.get`'s return
    type itself having to carry it (that stays a plain `BaseModel | None`,
    matching `KVCache.get`'s shape)."""

    entry_id: str
    similarity: float
    source_ref: str | None = None
    question: str | None = None


class SemanticCache:
    """Embedding-similarity `KVCache`, generic over schema type: `get`/
    `set` only ever round-trip `payload = reply.model_dump(mode="json")` /
    `schema.model_validate(payload)`, never inspecting individual fields —
    so any `BaseModel` output type works without this module knowing its
    shape. `namespace` (the lookup/storage scope passed to the backend)
    defaults to the schema's class name, so different structured-output
    types sharing one backend never collide; a caller can pass a narrower
    `namespace` of its own to shard the lookup further (e.g. so embedding
    similarity alone can't bridge two prompts a caller knows are
    non-interchangeable — see `tools.escalation.agent` sharding by
    the numbers in the question, since cosine similarity alone rates two
    otherwise-identical math problems with different operands as a near-1.0
    match).

    No backend configured (the default) always misses and stores nothing,
    so constructing one is behavior-neutral
    until a caller supplies a real `EmbeddingCacheStore`. Plain-text
    (`schema=None`) calls are always a miss/no-op: see the module docstring
    for why.
    """

    def __init__(self, backend: EmbeddingCacheStore | None = None, *, threshold: float = 0.95):
        self._backend = backend
        self.similarity_threshold = threshold
        # Set by `get` on a hit — see `SemanticCacheMatch`'s docstring for
        # why this rides alongside the return value instead of in it.
        self.last_match: SemanticCacheMatch | None = None

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
        namespace: str | None = None,
    ) -> BaseModel | None:
        self.last_match = None
        if self._backend is None or schema is None:
            return None
        embedding = await embed_text(_extract_text(messages))
        if embedding is None:
            return None
        found = await self._backend.find_similar(
            namespace=namespace or schema.__name__,
            embedding=embedding,
            threshold=self.similarity_threshold,
        )
        if found is None:
            return None
        self.last_match = SemanticCacheMatch(
            entry_id=found["entry_id"],
            similarity=found["similarity"],
            source_ref=found.get("source_ref"),
            question=found.get("question"),
        )
        return schema.model_validate(found["payload"])

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
        namespace: str | None = None,
        source_ref: str | None = None,
        question: str | None = None,
    ) -> None:
        # isinstance(reply, BaseModel) alone isn't enough: langchain_core's
        # AIMessage is itself a pydantic BaseModel, so a plain-text reply
        # would otherwise slip through — check against the specific schema.
        if self._backend is None or schema is None or not isinstance(reply, schema):
            return None
        embedding = await embed_text(_extract_text(messages))
        if embedding is None:
            return None
        await self._backend.save(
            namespace=namespace or schema.__name__,
            embedding=embedding,
            payload=reply.model_dump(mode="json"),
            source_ref=source_ref,
            question=question,
        )
