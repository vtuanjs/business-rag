"""Content-addressed reuse of ingestion's per-chunk LLM output (ADR 0023).

`DocumentFile.content_hash` is all-or-nothing: it answers "did this file
change?" and nothing finer. So correcting one paragraph of a 200-chunk policy
re-runs `enrich` + `expand` + `entities` for all 200 chunks — 600 model calls
to redo work whose inputs were byte-identical to last time. This module is the
finer-grained answer: each of those passes is a pure function of (its prompt,
its config, the document title, the chunk text), so its output can be cached
under a hash of exactly those things and served back on the next ingest.

`ArtifactCache` is the per-pass facade over `ChunkArtifactStore`. It is
deliberately batch-shaped — one lookup for the whole chunk list before any
model call, one write for the misses afterwards — because a pipeline being
optimized for cost should not acquire N round-trips of latency in exchange.

Two rules the passes rely on:

- **Only successful calls are cached.** Every pass here is best-effort and
  degrades to `None` on failure; persisting that would turn a five-minute
  provider outage into a permanently uncontextualized chunk, since the next
  ingest would hit the cache instead of retrying.
- **The model id is not part of the key.** A chain has fallbacks, so which
  member actually answered varies run to run; keying on it would mean a cache
  that only hits when the same provider happened to be up both times. The
  prompt *is* in the key, so editing a `data/prompts/*.yaml` file correctly
  misses rather than serving text the current prompt would never produce.
"""

import functools
import hashlib
import logging
from typing import Sequence

from observability.otel import update_current_span
from pkg.utils import uuid7
from storages.interface import ChunkArtifactStore
from storages.postgres.models import ChunkArtifact, ChunkArtifactKind

logger = logging.getLogger(__name__)

_KEY_SEPARATOR = "\x00"


@functools.lru_cache(maxsize=None)
def _prompt_hash(prompt: str) -> str:
    """Short digest of a prompt's full text — the part of a cache key that
    invalidates every artifact of a pass when its `data/prompts/*.yaml` file
    is edited. Cached because it's recomputed once per chunk otherwise."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


class ArtifactCache:
    """One ingestion pass's view of the artifact cache.

    `salt` carries everything besides the per-chunk text that the pass's
    prompt input depends on — the document title for the three text passes,
    plus the question cap for `expand`. It's folded into every key this
    instance mints, so a retitled document re-derives rather than serving
    headers that name the old title.

    A `None` store (no cache configured, or `ingestion_artifact_cache_enabled`
    off) makes every method a no-op that reports a miss for everything, so the
    passes need no branching of their own."""

    def __init__(
        self,
        store: ChunkArtifactStore | None,
        *,
        kind: ChunkArtifactKind,
        prompt: str,
        salt: str = "",
    ) -> None:
        self._store = store
        self._kind = kind
        self._prompt_hash = _prompt_hash(prompt)
        self._salt = salt
        self._pending: list[ChunkArtifact] = []
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self._store is not None

    def key(self, content: str) -> str:
        """The cache key for one unit of input — a chunk's text, or the
        sha256 of a figure's PNG bytes."""
        parts = (self._kind.value, self._prompt_hash, self._salt, content)
        return hashlib.sha256(_KEY_SEPARATOR.join(parts).encode("utf-8")).hexdigest()

    async def load(self, keys: Sequence[str]) -> dict[str, dict]:
        """Fetches every hit for this pass in one query and records the
        hit/miss split. Never raises: the cache is an optimization, so a
        broken lookup must degrade to recomputing rather than fail an
        ingest."""
        if self._store is None or not keys:
            self.misses += len(keys)
            return {}
        unique = list(dict.fromkeys(keys))
        try:
            found = await self._store.get_many(unique)
        except Exception:  # noqa: BLE001 — a cache miss is always a safe answer
            logger.warning("artifact cache lookup failed for %s, recomputing", self._kind.value)
            self.misses += len(unique)
            return {}
        self.hits += len(found)
        self.misses += len(unique) - len(found)
        return found

    def stage(self, key: str, payload: dict) -> None:
        """Queues one freshly computed artifact for `flush`. Call only after
        a *successful* model call — see this module's docstring."""
        if self._store is None:
            return
        self._pending.append(
            ChunkArtifact(id=uuid7(), cache_key=key, kind=self._kind, payload=payload)
        )

    async def flush(self) -> None:
        """Writes the staged artifacts and stamps the pass's hit/miss split
        onto its span, so the saving is attributable in a trace rather than
        inferred from a suspiciously cheap run."""
        pending, self._pending = self._pending, []
        if self._store is not None and pending:
            try:
                await self._store.put_many(pending)
            except Exception:  # noqa: BLE001 — failing to cache must not fail an ingest
                logger.warning("artifact cache write failed for %s", self._kind.value)
        update_current_span(
            metadata={
                "artifact_cache_enabled": self.enabled,
                "artifact_cache_hits": self.hits,
                "artifact_cache_misses": self.misses,
            }
        )


def figure_content_key(png_bytes: bytes) -> str:
    """A figure's cache identity: the hash of its cropped PNG. Docling
    renders at a fixed DPI, so an unedited page crops to the same bytes on
    every re-parse and its caption is reused; an edited one doesn't and is
    re-captioned."""
    return hashlib.sha256(png_bytes).hexdigest()
