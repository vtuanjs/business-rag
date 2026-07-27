"""Content-addressed reuse of ingestion's per-chunk LLM output (ADR 0023):
re-ingesting a document whose text didn't change must cost zero model calls
for `enrich`/`expand`/`entities`/figure captions, while anything that would
change what the model produces (edited chunk text, edited prompt, retitled
document) must still miss. Plus the invariants that keep the cache from
degrading the corpus: failures are never cached, and a broken cache
recomputes rather than raising."""

from datetime import date

from ingestion.artifacts import ArtifactCache, figure_content_key
from ingestion.chunk import ChunkRecord
from ingestion.enrich import _ContextOutput, enrich_chunks
from ingestion.entities import _EntityExtractionOutput, _ExtractedEntity, extract_entities
from ingestion.expand import _ExpandOutput, expand_chunks
from settings import RagSettings
from storages.postgres.models import ChunkArtifact, ChunkArtifactKind
from storages.postgres.store import PostgresChunkArtifactStore


class ScriptedGateway:
    """Returns scripted replies in order, one per `chat` call — mirrors the
    stub in `tests/test_ingestion_entities.py`. Raises `IndexError` when a
    reply is requested that the script didn't provide, which is exactly the
    assertion these tests want: a cache hit must make no call at all."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeArtifactStore:
    """In-memory `ChunkArtifactStore`, so a pass can be run twice against the
    same cache without a DB."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.lookups = 0

    async def get_many(self, cache_keys):
        self.lookups += 1
        return {key: self.rows[key] for key in cache_keys if key in self.rows}

    async def put_many(self, artifacts):
        for artifact in artifacts:
            self.rows.setdefault(artifact.cache_key, artifact.payload)


def _chunk(ordinal: int, text: str) -> ChunkRecord:
    return ChunkRecord(ordinal=ordinal, text=text)


# --- key derivation -----------------------------------------------------------


def test_key_is_stable_and_separates_prompt_salt_kind_and_content():
    base = ArtifactCache(
        FakeArtifactStore(), kind=ChunkArtifactKind.CONTEXT, prompt="P", salt="Doc"
    )
    assert base.key("text") == base.key("text")

    # Anything that changes what the model would produce must change the key.
    other_prompt = ArtifactCache(
        FakeArtifactStore(), kind=ChunkArtifactKind.CONTEXT, prompt="P2", salt="Doc"
    )
    other_salt = ArtifactCache(
        FakeArtifactStore(), kind=ChunkArtifactKind.CONTEXT, prompt="P", salt="Other doc"
    )
    other_kind = ArtifactCache(
        FakeArtifactStore(), kind=ChunkArtifactKind.EXPANSION, prompt="P", salt="Doc"
    )
    keys = {
        base.key("text"),
        other_prompt.key("text"),
        other_salt.key("text"),
        other_kind.key("text"),
        base.key("different text"),
    }
    assert len(keys) == 5


def test_figure_content_key_tracks_the_png_bytes():
    assert figure_content_key(b"abc") == figure_content_key(b"abc")
    assert figure_content_key(b"abc") != figure_content_key(b"abd")


# --- enrich -------------------------------------------------------------------


async def test_enrich_reuses_cached_header_on_a_second_ingest():
    store = FakeArtifactStore()
    first = ScriptedGateway([_ContextOutput(header="About refunds.")])
    out = await enrich_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=first, artifact_store=store
    )
    assert out[0].context_header == "About refunds."
    assert first.calls == 1

    # Second run: an empty script, so any model call would raise IndexError.
    second = ScriptedGateway([])
    out = await enrich_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=second, artifact_store=store
    )
    assert out[0].context_header == "About refunds."
    assert second.calls == 0


async def test_enrich_recomputes_when_the_chunk_text_changed():
    store = FakeArtifactStore()
    await enrich_chunks(
        [_chunk(0, "alpha")],
        document_title="Doc",
        gateway=ScriptedGateway([_ContextOutput(header="first")]),
        artifact_store=store,
    )
    edited = ScriptedGateway([_ContextOutput(header="second")])
    out = await enrich_chunks(
        [_chunk(0, "alpha edited")], document_title="Doc", gateway=edited, artifact_store=store
    )
    assert out[0].context_header == "second"
    assert edited.calls == 1


async def test_enrich_does_not_cache_a_failed_call():
    """A best-effort pass degrades to no header on failure. Caching that would
    turn a transient provider outage into a permanently uncontextualized
    chunk, since the retry would hit the cache instead of the model."""
    store = FakeArtifactStore()
    await enrich_chunks(
        [_chunk(0, "alpha")],
        document_title="Doc",
        gateway=ScriptedGateway([RuntimeError("model down")]),
        artifact_store=store,
    )
    assert store.rows == {}

    retry = ScriptedGateway([_ContextOutput(header="recovered")])
    out = await enrich_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=retry, artifact_store=store
    )
    assert out[0].context_header == "recovered"
    assert retry.calls == 1


async def test_enrich_applies_a_new_as_of_date_to_a_cached_header():
    """`valid_from` is prefixed deterministically, not generated, so
    correcting a file's as-of date re-embeds every chunk under the new date
    without paying to regenerate a single header (ADR 0019 + 0023)."""
    store = FakeArtifactStore()
    await enrich_chunks(
        [_chunk(0, "alpha")],
        document_title="Doc",
        valid_from=date(2024, 1, 1),
        gateway=ScriptedGateway([_ContextOutput(header="About refunds.")]),
        artifact_store=store,
    )
    corrected = ScriptedGateway([])
    out = await enrich_chunks(
        [_chunk(0, "alpha")],
        document_title="Doc",
        valid_from=date(2025, 6, 30),
        gateway=corrected,
        artifact_store=store,
    )
    assert out[0].context_header == "As of 2025-06-30. About refunds."
    assert corrected.calls == 0


async def test_only_changed_chunks_pay_for_a_call():
    """The whole point: an edit to one chunk of a document must not re-derive
    its neighbours."""
    store = FakeArtifactStore()
    chunks = [_chunk(0, "alpha"), _chunk(1, "beta"), _chunk(2, "gamma")]
    first = ScriptedGateway([_ContextOutput(header=f"h{i}") for i in range(3)])
    await enrich_chunks(chunks, document_title="Doc", gateway=first, artifact_store=store)
    assert first.calls == 3

    edited = [_chunk(0, "alpha"), _chunk(1, "beta rewritten"), _chunk(2, "gamma")]
    second = ScriptedGateway([_ContextOutput(header="new h1")])
    out = await enrich_chunks(edited, document_title="Doc", gateway=second, artifact_store=store)
    assert second.calls == 1
    assert [c.context_header for c in out] == ["h0", "new h1", "h2"]


# --- expand -------------------------------------------------------------------


async def test_expand_reuses_raw_output_so_a_retuned_cap_needs_no_call(monkeypatch):
    """The cached payload is the model's raw questions/synonyms, so changing
    `doc_expansion_max_questions` re-slices what's stored rather than
    regenerating it — which is why the cap is absent from the cache key."""
    store = FakeArtifactStore()
    first = ScriptedGateway([_ExpandOutput(questions=["q1", "q2", "q3"], synonyms=["s"])])
    out = await expand_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=first, artifact_store=store
    )
    assert out[0].expansion == "q1 q2 q3 s"

    retuned = RagSettings(_env_file=None, doc_expansion_max_questions=1)
    monkeypatch.setattr("ingestion.expand.get_settings", lambda: retuned)
    second = ScriptedGateway([])
    out = await expand_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=second, artifact_store=store
    )
    assert out[0].expansion == "q1 s"
    assert second.calls == 0


# --- entities -----------------------------------------------------------------


async def test_entities_reuses_cached_extraction():
    store = FakeArtifactStore()
    extracted = _EntityExtractionOutput(
        entities=[_ExtractedEntity(name="PostgreSQL", type="technology", description="a database")]
    )
    first = ScriptedGateway([extracted])
    records, _ = await extract_entities(
        [_chunk(0, "alpha")], document_title="Doc", gateway=first, artifact_store=store
    )
    assert [r.name for r in records] == ["PostgreSQL"]
    assert first.calls == 1

    second = ScriptedGateway([])
    records, _ = await extract_entities(
        [_chunk(0, "alpha")], document_title="Doc", gateway=second, artifact_store=store
    )
    assert [(r.name, r.type, r.description) for r in records] == [
        ("PostgreSQL", "technology", "a database")
    ]
    assert second.calls == 0


# --- degradation --------------------------------------------------------------


async def test_a_broken_cache_recomputes_instead_of_failing_the_ingest():
    class BrokenStore:
        async def get_many(self, cache_keys):
            raise RuntimeError("cache table gone")

        async def put_many(self, artifacts):
            raise RuntimeError("cache table gone")

    gateway = ScriptedGateway([_ContextOutput(header="computed anyway")])
    out = await enrich_chunks(
        [_chunk(0, "alpha")], document_title="Doc", gateway=gateway, artifact_store=BrokenStore()
    )
    assert out[0].context_header == "computed anyway"


async def test_no_store_means_every_chunk_is_computed():
    gateway = ScriptedGateway([_ContextOutput(header="h")])
    out = await enrich_chunks([_chunk(0, "alpha")], document_title="Doc", gateway=gateway)
    assert out[0].context_header == "h"
    assert gateway.calls == 1


# --- the Postgres-backed store ------------------------------------------------


async def test_store_round_trips_and_tolerates_a_concurrent_duplicate(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresChunkArtifactStore(session)
        await store.put_many(
            [
                ChunkArtifact(
                    cache_key="k1", kind=ChunkArtifactKind.CONTEXT, payload={"header": "a"}
                ),
                ChunkArtifact(cache_key="k2", kind=ChunkArtifactKind.EXPANSION, payload={"q": []}),
            ]
        )
        assert await store.get_many(["k1", "k2", "missing"]) == {
            "k1": {"header": "a"},
            "k2": {"q": []},
        }

        # Two files ingesting in parallel can carry the same chunk text; losing
        # that race is a cache hit next time, not an ingest failure.
        await store.put_many(
            [
                ChunkArtifact(
                    cache_key="k1", kind=ChunkArtifactKind.CONTEXT, payload={"header": "b"}
                ),
                ChunkArtifact(
                    cache_key="k3", kind=ChunkArtifactKind.CONTEXT, payload={"header": "c"}
                ),
            ]
        )
        found = await store.get_many(["k1", "k3"])
        assert found["k1"] == {"header": "a"}  # first writer wins, unchanged
        assert found["k3"] == {"header": "c"}  # the rest of the batch still lands


async def test_store_no_ops_on_empty_input(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresChunkArtifactStore(session)
        await store.put_many([])
        assert await store.get_many([]) == {}
