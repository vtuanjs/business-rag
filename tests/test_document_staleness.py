"""Knowledge-base maintenance: a file's `valid_from` as-of date reaching the
embedded text, and `superseded_by_id` dropping a replaced file out of every
retrieval channel while keeping its rows.

Covers the two failure modes that make staleness silent rather than loud: an
as-of edit that the content-hash skip would swallow (leaving chunks embedding
the old date forever), and a superseded file that one channel still returns
after the others stopped."""

from datetime import date

import pytest
from sqlmodel import select

from ingestion.enrich import as_of_prefix, enrich_chunks
from ingestion.chunk import ChunkRecord
from ingestion.sync import sync_document_file
from storages.postgres.models import (
    Chunk,
    ChunkEntity,
    Document,
    DocumentFile,
    Entity,
)
from storages.postgres.store import (
    PostgresChunkStore,
    PostgresDocumentFileStore,
    PostgresDocumentStore,
    PostgresEntityStore,
    PostgresFigureStore,
)

_AS_OF = date(2024, 3, 1)


@pytest.fixture
def _stub_embed(monkeypatch):
    async def _fake_embed(text, *, model_chain, is_query):
        return [0.1] * 8

    monkeypatch.setattr("ingestion.sync.embed_text", _fake_embed)


class _FakeParsed:
    def __init__(self, markdown: str) -> None:
        self._markdown = markdown
        self.page_count = 1

    def markdown(self) -> str:
        return self._markdown


def _stub_stages(markdown: str, *, chunk_text: str):
    def parse(_path):
        return _FakeParsed(markdown)

    def chunk(_parsed):
        return [ChunkRecord(ordinal=0, text=chunk_text)]

    async def enrich(records, **kwargs):
        return records

    async def expand(records, **kwargs):
        return records

    async def process_figures(*args, **kwargs):
        return []

    async def process_entities(*args, **kwargs):
        return [], []

    return dict(
        parse=parse,
        chunk=chunk,
        enrich=enrich,
        expand=expand,
        process_figures=process_figures,
        process_entities=process_entities,
    )


async def _run_sync(session, document_file, *, markdown, chunk_text="x"):
    return await sync_document_file(
        document_file=document_file,
        document_store=PostgresDocumentStore(session),
        document_file_store=PostgresDocumentFileStore(session),
        chunk_store=PostgresChunkStore(session),
        figure_store=PostgresFigureStore(session),
        entity_store=PostgresEntityStore(session),
        object_store=None,
        **_stub_stages(markdown, chunk_text=chunk_text),
    )


class TestAsOfHeader:
    """`valid_from` reaches retrieval only via `context_header` — which is
    what gets embedded, reranked, and full-text indexed."""

    async def test_prefix_is_prepended_to_the_model_written_header(self, monkeypatch):
        async def _fake_run(self, data):
            class _Out:
                header = "This chunk covers refund policy."

            return _Out()

        monkeypatch.setattr("modules.base.BaseModule.run", _fake_run)
        records = await enrich_chunks(
            [ChunkRecord(ordinal=0, text="body")], document_title="Doc", valid_from=_AS_OF
        )
        assert records[0].context_header == "As of 2024-03-01. This chunk covers refund policy."

    async def test_prefix_survives_an_enrich_failure(self, monkeypatch):
        """The whole point of prefixing deterministically rather than asking
        the model to mention the date: enrich is best-effort, so a header the
        model was supposed to write can simply not exist."""

        async def _boom(self, data):
            raise RuntimeError("model down")

        monkeypatch.setattr("modules.base.BaseModule.run", _boom)
        records = await enrich_chunks(
            [ChunkRecord(ordinal=0, text="body")], document_title="Doc", valid_from=_AS_OF
        )
        assert records[0].context_header == "As of 2024-03-01."

    async def test_no_date_leaves_the_header_untouched(self, monkeypatch):
        async def _fake_run(self, data):
            class _Out:
                header = "A header."

            return _Out()

        monkeypatch.setattr("modules.base.BaseModule.run", _fake_run)
        records = await enrich_chunks(
            [ChunkRecord(ordinal=0, text="body")], document_title="Doc", valid_from=None
        )
        assert records[0].context_header == "A header."
        assert as_of_prefix(None) == ""


class TestContentHashCoversAsOf:
    async def test_changing_valid_from_forces_a_reembed(self, sqlite_session_factory, _stub_embed):
        """Without `valid_from` in the hash the sync would skip, and the
        chunks would keep embedding the previous date with no way to correct
        it short of re-uploading the file."""
        async with sqlite_session_factory() as session:
            document_store = PostgresDocumentStore(session)
            file_store = PostgresDocumentFileStore(session)
            document = await document_store.create(Document(title="Doc"))
            file = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/a", valid_from=_AS_OF)
            )

            first = await _run_sync(session, file, markdown="same")
            assert first.skipped is False

            # Same bytes, same markdown, unchanged date → skip (the existing
            # optimization must still hold).
            reloaded = await file_store.get(file.id)
            assert (await _run_sync(session, reloaded, markdown="same")).skipped is True

            await file_store.set_valid_from(file.id, date(2025, 1, 1))
            reloaded = await file_store.get(file.id)
            assert (await _run_sync(session, reloaded, markdown="same")).skipped is False


class TestSupersession:
    async def test_mark_superseded_excludes_from_dense_search(
        self, sqlite_session_factory, _stub_embed
    ):
        async with sqlite_session_factory() as session:
            document_store = PostgresDocumentStore(session)
            file_store = PostgresDocumentFileStore(session)
            chunk_store = PostgresChunkStore(session)

            document = await document_store.create(Document(title="Doc"))
            old = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/old")
            )
            new = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/new")
            )
            await _run_sync(session, old, markdown="old body", chunk_text="stale")
            await _run_sync(session, new, markdown="new body", chunk_text="fresh")

            found = await chunk_store.dense_search(embedding=[0.1] * 8, limit=10)
            assert {c.text for c, _ in found} == {"stale", "fresh"}

            await file_store.mark_superseded(old.id, superseded_by_id=new.id)

            found = await chunk_store.dense_search(embedding=[0.1] * 8, limit=10)
            assert {c.text for c, _ in found} == {"fresh"}

            # Rows retained, not deleted — an old citation still resolves and
            # the replacement is auditable.
            rows = (await session.exec(select(Chunk).where(Chunk.document_file_id == old.id))).all()
            assert [r.text for r in rows] == ["stale"]
            assert (await file_store.get(old.id)).superseded_by_id == new.id

    async def test_legacy_chunk_without_a_file_id_is_kept(self, sqlite_session_factory):
        """`_not_superseded_filter` fails open: a pre-multi-file chunk was
        never superseded by anything, and dropping every one of them from
        retrieval would be far worse than retrieving an unmarked chunk."""
        async with sqlite_session_factory() as session:
            document_store = PostgresDocumentStore(session)
            chunk_store = PostgresChunkStore(session)
            document = await document_store.create(Document(title="Doc"))
            session.add(
                Chunk(
                    document_id=document.id,
                    document_file_id=None,
                    ordinal=0,
                    text="legacy",
                    embedding=[0.1] * 8,
                )
            )
            await session.commit()

            found = await chunk_store.dense_search(embedding=[0.1] * 8, limit=10)
            assert [c.text for c, _ in found] == ["legacy"]

    async def test_graph_channel_cannot_resurrect_a_superseded_chunk(self, sqlite_session_factory):
        """The graph channel reaches chunks through `chunk_entities`, not the
        chunk query — so it needs its own exclusion or a hop resurrects what
        dense/sparse just dropped."""
        async with sqlite_session_factory() as session:
            document_store = PostgresDocumentStore(session)
            file_store = PostgresDocumentFileStore(session)
            entity_store = PostgresEntityStore(session)

            document = await document_store.create(Document(title="Doc"))
            old = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/old")
            )
            new = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/new")
            )
            chunk = Chunk(
                document_id=document.id,
                document_file_id=old.id,
                ordinal=0,
                text="stale",
                embedding=[0.1] * 8,
            )
            entity = Entity(
                document_id=document.id,
                document_file_id=old.id,
                name="Refunds",
                type="TOPIC",
                embedding=[0.1] * 8,
            )
            session.add_all([chunk, entity])
            await session.commit()
            session.add(
                ChunkEntity(
                    chunk_id=chunk.id,
                    entity_id=entity.id,
                    document_id=document.id,
                    document_file_id=old.id,
                )
            )
            await session.commit()

            found = await entity_store.graph_search(embedding=[0.1] * 8)
            assert [c.text for c, _ in found] == ["stale"]

            await file_store.mark_superseded(old.id, superseded_by_id=new.id)
            found = await entity_store.graph_search(embedding=[0.1] * 8)
            assert found == []

    async def test_a_file_cannot_supersede_itself(self, sqlite_session_factory):
        async with sqlite_session_factory() as session:
            document_store = PostgresDocumentStore(session)
            file_store = PostgresDocumentFileStore(session)
            document = await document_store.create(Document(title="Doc"))
            file = await file_store.create(
                DocumentFile(document_id=document.id, source_uri="/files/a")
            )
            with pytest.raises(ValueError):
                await file_store.mark_superseded(file.id, superseded_by_id=file.id)
