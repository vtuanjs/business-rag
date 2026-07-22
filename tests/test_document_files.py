"""Multi-file document model: `DocumentFileStore` CRUD + per-file cascade,
the container status aggregation rule, and `sync_document_file` appending a
new file's chunks without wiping a sibling file's (and skipping an unchanged
file). Uses the Postgres stores over the in-memory SQLite session, with the
ingestion stages injected as stubs so no Docling/model is needed."""

import pytest

from ingestion.chunk import ChunkRecord
from ingestion.status import aggregate_document_status
from ingestion.sync import sync_document_file
from storages.postgres.models import (
    Chunk,
    Document,
    DocumentFile,
    DocumentStatus,
    Figure,
)
from storages.postgres.store import (
    PostgresChunkStore,
    PostgresDocumentFileStore,
    PostgresDocumentStore,
    PostgresEntityStore,
    PostgresFigureStore,
)


def test_aggregate_document_status_precedence():
    assert aggregate_document_status([]) == DocumentStatus.PENDING
    assert aggregate_document_status(["READY", "READY"]) == DocumentStatus.READY
    assert aggregate_document_status(["READY", "PENDING"]) == DocumentStatus.PENDING
    assert aggregate_document_status(["READY", "PROCESSING"]) == DocumentStatus.PROCESSING
    # FAILED dominates everything, so a partial ingestion is loud.
    assert aggregate_document_status(["READY", "FAILED"]) == DocumentStatus.FAILED
    assert aggregate_document_status(["PROCESSING", "FAILED"]) == DocumentStatus.FAILED


async def test_document_file_store_crud_and_cascade(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        document_store = PostgresDocumentStore(session)
        file_store = PostgresDocumentFileStore(session)

        document = await document_store.create(Document(title="Doc"))
        file_a = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/a")
        )
        file_b = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/b")
        )
        session.add_all(
            [
                Chunk(document_id=document.id, document_file_id=file_a.id, ordinal=0, text="a"),
                Chunk(document_id=document.id, document_file_id=file_b.id, ordinal=0, text="b"),
                Figure(document_id=document.id, document_file_id=file_a.id, object_key="a-fig"),
            ]
        )
        await session.commit()

        assert (await file_store.get_by_source_uri("/files/a")).id == file_a.id
        listed = await file_store.list_for_document(document.id)
        assert {f.id for f in listed} == {file_a.id, file_b.id}

        await file_store.set_status(
            file_a.id, status=DocumentStatus.READY, content_hash="h", page_count=3
        )
        refreshed = await file_store.get(file_a.id)
        assert refreshed.status == DocumentStatus.READY
        assert refreshed.content_hash == "h"
        assert refreshed.page_count == 3

        # Deleting file A drops only its children, leaving file B's intact.
        assert await file_store.delete_with_children(file_a.id) is True
        assert await file_store.get(file_a.id) is None
        assert await file_store.get(file_b.id) is not None
        from sqlmodel import select

        a_chunks = (
            await session.exec(select(Chunk).where(Chunk.document_file_id == file_a.id))
        ).all()
        b_chunks = (
            await session.exec(select(Chunk).where(Chunk.document_file_id == file_b.id))
        ).all()
        assert a_chunks == []
        assert len(b_chunks) == 1


@pytest.fixture
def _stub_embed(monkeypatch):
    async def _fake_embed(text, *, model, is_query):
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


async def _run_sync(session, document_file, *, markdown, chunk_text):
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


async def test_sync_document_file_appends_without_wiping_siblings(
    sqlite_session_factory, _stub_embed
):
    async with sqlite_session_factory() as session:
        document_store = PostgresDocumentStore(session)
        file_store = PostgresDocumentFileStore(session)

        document = await document_store.create(Document(title="Doc"))
        file_a = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/a")
        )
        file_b = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/b")
        )

        await _run_sync(session, file_a, markdown="A body", chunk_text="alpha")
        await _run_sync(session, file_b, markdown="B body", chunk_text="beta")

        from sqlmodel import select

        a_chunks = (
            await session.exec(select(Chunk).where(Chunk.document_file_id == file_a.id))
        ).all()
        b_chunks = (
            await session.exec(select(Chunk).where(Chunk.document_file_id == file_b.id))
        ).all()
        assert [c.text for c in a_chunks] == ["alpha"]
        assert [c.text for c in b_chunks] == ["beta"]

        # Both files READY → container READY (aggregate rollup).
        container = await document_store.get(document.id)
        assert container.status == DocumentStatus.READY


def _stub_stages_with_entities(markdown: str, *, chunk_text: str, entities, relations):
    stages = _stub_stages(markdown, chunk_text=chunk_text)

    async def process_entities(*args, **kwargs):
        return entities, relations

    stages["process_entities"] = process_entities
    return stages


async def test_sync_document_file_reuses_entity_from_another_file_in_same_document(
    sqlite_session_factory, _stub_embed
):
    """A document ingested in parts ("part 1"/"part 2"): part 2's extraction
    spells the same real-world entity differently ("PostgreSQL" vs part 1's
    "Postgres") — this must resolve to the *same* entity row, not a second
    one, so the document's knowledge graph doesn't grow a duplicate node
    every time a new part is added."""
    from ingestion.entities import EntityRecord
    from storages.postgres.models import ChunkEntity

    async with sqlite_session_factory() as session:
        document_store = PostgresDocumentStore(session)
        file_store = PostgresDocumentFileStore(session)
        entity_store = PostgresEntityStore(session)

        document = await document_store.create(Document(title="Doc"))
        file_a = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/part-1")
        )
        file_b = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/part-2")
        )

        await sync_document_file(
            document_file=file_a,
            document_store=document_store,
            document_file_store=file_store,
            chunk_store=PostgresChunkStore(session),
            figure_store=PostgresFigureStore(session),
            entity_store=entity_store,
            object_store=None,
            **_stub_stages_with_entities(
                "Part 1",
                chunk_text="uses postgres",
                entities=[EntityRecord(name="Postgres", type="PRODUCT", chunk_ordinals={0})],
                relations=[],
            ),
        )

        reloaded_b = await file_store.get(file_b.id)
        await sync_document_file(
            document_file=reloaded_b,
            document_store=document_store,
            document_file_store=file_store,
            chunk_store=PostgresChunkStore(session),
            figure_store=PostgresFigureStore(session),
            entity_store=entity_store,
            object_store=None,
            **_stub_stages_with_entities(
                "Part 2",
                chunk_text="backed by postgresql",
                entities=[EntityRecord(name="PostgreSQL", type="PRODUCT", chunk_ordinals={0})],
                relations=[],
            ),
        )

        entities, _ = await entity_store.get_graph_for_document(document.id)
        assert len(entities) == 1
        survivor = entities[0]
        assert survivor.name == "Postgres"  # part 1's spelling — the original row
        assert survivor.document_file_id == file_a.id

        from sqlmodel import select

        links = (
            await session.exec(select(ChunkEntity).where(ChunkEntity.entity_id == survivor.id))
        ).all()
        # One link per file's chunk, both pointing at the single surviving entity.
        assert {link.document_file_id for link in links} == {file_a.id, file_b.id}
        assert len(links) == 2


async def test_sync_document_file_skips_unchanged_hash(sqlite_session_factory, _stub_embed):
    async with sqlite_session_factory() as session:
        document_store = PostgresDocumentStore(session)
        file_store = PostgresDocumentFileStore(session)

        document = await document_store.create(Document(title="Doc"))
        file_a = await file_store.create(
            DocumentFile(document_id=document.id, source_uri="/files/a")
        )

        first = await _run_sync(session, file_a, markdown="same", chunk_text="x")
        assert first.skipped is False

        reloaded = await file_store.get(file_a.id)
        second = await _run_sync(session, reloaded, markdown="same", chunk_text="x")
        assert second.skipped is True
