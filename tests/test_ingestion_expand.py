"""`ingestion.expand` (Doc2Query document expansion): one best-effort LLM call
per chunk folds predicted user questions + synonyms into `ChunkRecord.expansion`,
and `sync_document_file` concatenates that into the *embedded* text (never the
clean `text`/reranker input) — gated by `RagSettings.doc_expansion_enabled`."""

import pytest

from ingestion.chunk import ChunkRecord
from ingestion.expand import _ExpandOutput, expand_chunks, format_expansion
from ingestion.sync import sync_document_file
from settings import RagSettings
from storages.postgres.models import Chunk, Document, DocumentFile
from storages.postgres.store import (
    PostgresChunkStore,
    PostgresDocumentFileStore,
    PostgresDocumentStore,
    PostgresEntityStore,
    PostgresFigureStore,
)


class ScriptedGateway:
    """Returns scripted replies in order, one per `chat` call — mirrors the
    stub in `tests/test_ingestion_entities.py`/`tests/test_tool_router.py`."""

    def __init__(self, replies):
        self.replies = list(replies)

    async def chat(self, messages, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _chunk(ordinal: int, text: str) -> ChunkRecord:
    return ChunkRecord(ordinal=ordinal, text=text)


def test_format_expansion_joins_caps_and_returns_none_when_empty():
    assert format_expansion(["a", "b"], ["x"], max_questions=5) == "a b x"
    # Questions capped before synonyms are appended.
    assert format_expansion(["q1", "q2", "q3"], ["s"], max_questions=2) == "q1 q2 s"
    # Whitespace-only / empty produce nothing usable → None (indistinguishable
    # from a skipped chunk downstream).
    assert format_expansion([], [], max_questions=5) is None
    assert format_expansion(["  "], [""], max_questions=5) is None


async def test_expand_chunks_sets_expansion_from_questions_and_synonyms():
    gateway = ScriptedGateway(
        [_ExpandOutput(questions=["how do I get a refund?"], synonyms=["money back"])]
    )
    chunks = [_chunk(0, "Our refund policy allows returns within 30 days.")]
    out = await expand_chunks(chunks, document_title="Policy", gateway=gateway)
    assert out[0].expansion == "how do I get a refund? money back"


async def test_expand_chunks_is_best_effort_on_failure():
    # concurrency=1 serializes the calls so the scripted replies map to chunks
    # in order (the first call — chunk 0 — raises).
    gateway = ScriptedGateway(
        [RuntimeError("model down"), _ExpandOutput(questions=["q"], synonyms=[])]
    )
    chunks = [_chunk(0, "alpha"), _chunk(1, "beta")]
    out = await expand_chunks(chunks, document_title="Doc", gateway=gateway, concurrency=1)
    assert out[0].expansion is None  # failed chunk stays unexpanded, never raises
    assert out[1].expansion == "q"


# --- sync integration ---------------------------------------------------------


@pytest.fixture
def _capture_embed(monkeypatch):
    captured: list[str] = []

    async def _fake_embed(text, *, model_chain, is_query):
        captured.append(text)
        return [0.1] * 8

    monkeypatch.setattr("ingestion.sync.embed_text", _fake_embed)
    return captured


class _FakeParsed:
    def __init__(self, markdown: str) -> None:
        self._markdown = markdown
        self.page_count = 1

    def markdown(self) -> str:
        return self._markdown


def _stub_stages(*, chunk_text: str, expansion: str | None):
    def parse(_path):
        return _FakeParsed("md body")

    def chunk(_parsed):
        return [ChunkRecord(ordinal=0, text=chunk_text)]

    async def enrich(records, **kwargs):
        return records

    async def expand(records, **kwargs):
        for record in records:
            record.expansion = expansion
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


async def _run(session, document_file, stages):
    return await sync_document_file(
        document_file=document_file,
        document_store=PostgresDocumentStore(session),
        document_file_store=PostgresDocumentFileStore(session),
        chunk_store=PostgresChunkStore(session),
        figure_store=PostgresFigureStore(session),
        entity_store=PostgresEntityStore(session),
        object_store=None,
        **stages,
    )


async def test_sync_folds_expansion_into_embed_input_and_persists_clean_text(
    sqlite_session_factory, _capture_embed
):
    async with sqlite_session_factory() as session:
        document = await PostgresDocumentStore(session).create(Document(title="Doc"))
        file = await PostgresDocumentFileStore(session).create(
            DocumentFile(document_id=document.id, source_uri="/files/a")
        )
        await _run(session, file, _stub_stages(chunk_text="body text", expansion="q1 q2 syn"))

        # Expansion is prepended to the embedded text (context_header is None
        # here, so order is expansion then text).
        assert _capture_embed == ["q1 q2 syn\n\nbody text"]

        from sqlmodel import select

        chunks = (await session.exec(select(Chunk).where(Chunk.document_file_id == file.id))).all()
        assert chunks[0].expansion == "q1 q2 syn"
        assert chunks[0].text == "body text"  # stored text stays clean (no expansion)


async def test_sync_skips_expansion_when_disabled(
    sqlite_session_factory, _capture_embed, monkeypatch
):
    monkeypatch.setattr(
        "ingestion.sync.get_settings",
        lambda: RagSettings(_env_file=None, doc_expansion_enabled=False),
    )
    called = False

    async def expand(records, **kwargs):
        nonlocal called
        called = True
        for record in records:
            record.expansion = "SHOULD NOT APPEAR"
        return records

    stages = _stub_stages(chunk_text="body", expansion="x")
    stages["expand"] = expand

    async with sqlite_session_factory() as session:
        document = await PostgresDocumentStore(session).create(Document(title="Doc"))
        file = await PostgresDocumentFileStore(session).create(
            DocumentFile(document_id=document.id, source_uri="/files/a")
        )
        await _run(session, file, stages)

        assert called is False  # gated off → expand never invoked
        assert _capture_embed == ["body"]  # nothing folded into the embed input

        from sqlmodel import select

        chunks = (await session.exec(select(Chunk).where(Chunk.document_file_id == file.id))).all()
        assert chunks[0].expansion is None
