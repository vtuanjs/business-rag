"""'Stay on document': `RagFlow._handle_document_focus` decides whether a
focus candidate flagged by `search_documents` (via `search_document_focus_var`)
gets asked about or auto-pinned, and `retrieve_chunks`/the store layer honor a
pinned `document_ids` scope. See docs/adr note in CLAUDE.md's "Retrieval"
section and `agents.flows.rag_flow._handle_document_focus`.
"""

from contextlib import asynccontextmanager

from langchain_core.messages import SystemMessage

from agents.context import RagContext
from agents.flows.rag_flow import _DOCUMENT_FOCUS_NOTE, RagFlow
from agents.state import RagState
from retrieval.fuse import FusedResult
from retrieval.pipeline import retrieve_chunks
from settings import RagSettings
from storages.postgres.models import Chunk
from tools.documents.search import DocumentFocusSignal, document_focus_var


def _flow(*, document_ids=None, pending_document_id=None, pending_document_streak=0) -> RagFlow:
    from langchain_core.messages import HumanMessage

    state = RagState(
        messages=[HumanMessage(content="q")],
        document_ids=document_ids or [],
        pending_document_id=pending_document_id,
        pending_document_streak=pending_document_streak,
    )
    return RagFlow(state, RagContext(), gateway=object())


async def _return_empty_dict(*args, **kwargs):
    return {}


def _stub_settings(monkeypatch, **overrides):
    from agents.flows import rag_flow as rag_flow_module

    settings = RagSettings(_env_file=None, **overrides)
    monkeypatch.setattr(rag_flow_module, "get_settings", lambda: settings)
    return settings


class TestHandleDocumentFocus:
    def test_disabled_setting_is_a_no_op(self, monkeypatch):
        _stub_settings(monkeypatch, document_pinning_enabled=False)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow()
        messages: list = []

        flow._handle_document_focus(messages, "tell me more")

        assert flow.state.document_ids == []
        assert flow.state.pending_document_id is None
        assert messages == []
        assert flow._document_pin_note_pending is False

    def test_no_signal_is_a_no_op(self, monkeypatch):
        _stub_settings(monkeypatch)
        document_focus_var.set(None)
        flow = _flow()
        messages: list = []

        flow._handle_document_focus(messages, "anything")

        assert flow.state.document_ids == []
        assert flow.state.pending_document_id is None

    def test_already_pinned_document_is_a_no_op(self, monkeypatch):
        _stub_settings(monkeypatch)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow(document_ids=["doc-1"])
        messages: list = []

        flow._handle_document_focus(messages, "more about doc one")

        assert flow.state.document_ids == ["doc-1"]
        assert flow.state.pending_document_id is None
        assert messages == []

    def test_first_detection_asks_instead_of_pinning(self, monkeypatch):
        _stub_settings(monkeypatch, document_pin_confirm_streak=2)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow()
        messages: list = []

        flow._handle_document_focus(messages, "what does doc one say about revenue?")

        assert flow.state.document_ids == []  # not pinned yet
        assert flow.state.pending_document_id == "doc-1"
        assert flow.state.pending_document_streak == 1
        assert not flow._document_pin_note_pending
        assert len(messages) == 1
        assert isinstance(messages[0], SystemMessage)
        assert "Doc One" in messages[0].content

    def test_second_matching_turn_auto_pins_via_streak(self, monkeypatch):
        _stub_settings(monkeypatch, document_pin_confirm_streak=2)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)
        messages: list = []

        flow._handle_document_focus(messages, "still asking about doc one")

        assert flow.state.document_ids == ["doc-1"]
        assert flow.state.pending_document_id is None
        assert flow.state.pending_document_streak == 0
        assert flow._document_pin_note_pending is True
        assert messages == []  # no ask notice on the turn that actually pins

    def test_explicit_confirmation_pins_immediately(self, monkeypatch):
        _stub_settings(monkeypatch, document_pin_confirm_streak=5)  # would otherwise need 5 turns
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)
        messages: list = []

        flow._handle_document_focus(messages, "yes")

        assert flow.state.document_ids == ["doc-1"]
        assert flow._document_pin_note_pending is True

    def test_switching_candidate_resets_streak(self, monkeypatch):
        _stub_settings(monkeypatch, document_pin_confirm_streak=2)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-2", title="Doc Two")])
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)
        messages: list = []

        flow._handle_document_focus(messages, "actually tell me about doc two")

        assert flow.state.pending_document_id == "doc-2"
        assert flow.state.pending_document_streak == 1
        assert flow.state.document_ids == []

    def test_pin_note_text_is_exact(self, monkeypatch):
        _stub_settings(monkeypatch, document_pin_confirm_streak=1)
        document_focus_var.set([DocumentFocusSignal(document_id="doc-1", title="Doc One")])
        flow = _flow()

        flow._handle_document_focus([], "yes")

        assert flow._document_pin_note_pending is True
        assert (
            _DOCUMENT_FOCUS_NOTE == "\n\nNote: based on your question, we will focus on this "
            "document only. If you want to add more document, you can tell me."
        )


class TestConfirmPendingDocumentFocus:
    """`_confirm_pending_document_focus` must pin a bare "yes" even when this
    turn never calls `search_documents` — a plain confirmation reply gives
    the model no reason to search again, so `_handle_document_focus` (which
    only ever runs after a round requested tool calls) would otherwise never
    see the confirmation at all."""

    def test_bare_yes_pins_without_a_fresh_search_signal(self, monkeypatch):
        _stub_settings(monkeypatch)
        document_focus_var.set(None)  # no search_documents call this turn
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)

        flow._confirm_pending_document_focus("yes")

        assert flow.state.document_ids == ["doc-1"]
        assert flow.state.pending_document_id is None
        assert flow.state.pending_document_streak == 0
        assert flow._document_pin_note_pending is True

    def test_no_pending_document_is_a_no_op(self, monkeypatch):
        _stub_settings(monkeypatch)
        flow = _flow()

        flow._confirm_pending_document_focus("yes")

        assert flow.state.document_ids == []
        assert flow._document_pin_note_pending is False

    def test_non_affirmative_reply_leaves_pending_untouched(self, monkeypatch):
        _stub_settings(monkeypatch)
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)

        flow._confirm_pending_document_focus("what about doc two instead?")

        assert flow.state.document_ids == []
        assert flow.state.pending_document_id == "doc-1"
        assert flow._document_pin_note_pending is False

    def test_disabled_setting_is_a_no_op(self, monkeypatch):
        _stub_settings(monkeypatch, document_pinning_enabled=False)
        flow = _flow(pending_document_id="doc-1", pending_document_streak=1)

        flow._confirm_pending_document_focus("yes")

        assert flow.state.document_ids == []
        assert flow.state.pending_document_id == "doc-1"


class TestDocumentFocusVarSurvivesTaskBoundary:
    """The regression that actually mattered: `search_documents` runs via
    `tool.ainvoke`, and LangChain executes a `StructuredTool`'s coroutine as
    a *new asyncio Task bound to a copied context*
    (`langchain_core.runnables.utils.coro_with_context`, used by
    `BaseTool.arun`). A plain `ContextVar.set()` inside that task only
    rebinds the variable in the copy — invisible back in the caller's
    context — so a naive contextvar hand-off would make `_handle_document_focus`
    see no signal no matter how confident the match, silently disabling the
    whole "stay on document" ask. This pins the fix: `document_focus_var`
    holds a shared mutable list that a child task mutates in place."""

    async def test_set_inside_a_copied_context_task_is_invisible(self):
        import asyncio
        import contextvars

        var: contextvars.ContextVar[str] = contextvars.ContextVar("v", default="unset")
        var.set("unset")

        async def child():
            var.set("mutated")

        ctx = contextvars.copy_context()
        await ctx.run(asyncio.create_task, child())
        # Demonstrates the trap `document_focus_var` had to avoid: `.set()`
        # inside a copied-context task never reaches the original context.
        assert var.get() == "unset"

    async def test_append_to_shared_list_inside_a_copied_context_task_is_visible(self):
        import asyncio
        import contextvars

        var: contextvars.ContextVar[list] = contextvars.ContextVar("v", default=None)
        var.set([])

        async def child():
            var.get().append("mutated")

        ctx = contextvars.copy_context()
        await ctx.run(asyncio.create_task, child())
        assert var.get() == ["mutated"]

    async def test_document_focus_var_reaches_handle_document_focus_across_tool_ainvoke(
        self, monkeypatch
    ):
        """End-to-end shape of the real bug: `_search` runs through the exact
        `StructuredTool.ainvoke` LangChain path (not a direct call), and the
        resulting signal must still be visible to `_handle_document_focus`
        afterwards."""
        import agents.flows.rag_flow as rag_flow_module
        from tools.documents import DOMAIN_TOOL
        from tools.documents.search import document_ids_var, principal_ids_var

        _stub_settings(monkeypatch, document_pin_confirm_streak=2)

        async def fake_retrieve_chunks(*args, **kwargs):
            from retrieval.rerank import RerankOutcome

            chunk = _chunk("c1", "doc-1")
            result = FusedResult(chunk=chunk, rrf_score=0.9)

            class _Outcome:
                counts = {"dense": 1, "sparse": 0, "graph": 0, "expansion": 0}
                fused = [result]
                rerank = RerankOutcome(results=[result], reranked=True)

            return _Outcome()

        # query_expansion_enabled=False so `_expand_query` short-circuits
        # without needing a gateway/model at all — this test must run with
        # no API keys and no network, same as every other test in the suite.
        search_settings = RagSettings(_env_file=None, query_expansion_enabled=False)
        monkeypatch.setattr("tools.documents.search.retrieve_chunks", fake_retrieve_chunks)
        monkeypatch.setattr("tools.documents.search.get_settings", lambda: search_settings)
        monkeypatch.setattr(rag_flow_module, "get_settings", lambda: search_settings)
        # Avoid real DB access — citation title/as-of-date lookups aren't
        # what's under test here, and the suite must run with no network/DB.
        monkeypatch.setattr("tools.documents.search._document_titles", _return_empty_dict)
        monkeypatch.setattr("tools.documents.search._as_of_dates", _return_empty_dict)

        principal_ids_var.set(None)
        document_ids_var.set(None)
        document_focus_var.set([])

        await DOMAIN_TOOL.ainvoke({"query": "what is doc one about?"})

        flow = _flow()
        messages: list = []
        flow._handle_document_focus(messages, "what is doc one about?")

        assert flow.state.pending_document_id == "doc-1"
        assert len(messages) == 1


def _chunk(chunk_id: str, document_id: str) -> Chunk:
    return Chunk(id=chunk_id, document_id=document_id, ordinal=0, text=f"text {chunk_id}")


class _FakeChunkStore:
    """Records the `document_ids` it was searched with, per channel."""

    def __init__(self, rows):
        self.rows = rows
        self.dense_calls: list[list[str] | None] = []
        self.sparse_calls: list[list[str] | None] = []

    async def dense_search(
        self, *, embedding, limit, collection_id=None, document_ids=None, principal_ids=None
    ):
        self.dense_calls.append(document_ids)
        if document_ids is None:
            return [(row, 0.1) for row in self.rows]
        return [(row, 0.1) for row in self.rows if row.document_id in document_ids]

    async def sparse_search(
        self, *, query, limit, collection_id=None, document_ids=None, principal_ids=None
    ):
        self.sparse_calls.append(document_ids)
        return []


def _factory(store):
    @asynccontextmanager
    async def cm():
        yield store

    return cm


async def _stub_embed_query(query):
    return [0.1, 0.2, 0.3]


class TestRetrievalDocumentIdsFilter:
    """`retrieve_chunks(document_ids=...)` reaches every channel's store
    call — the "stay on document" scope, threaded exactly like
    `principal_ids`/`collection_id`."""

    async def test_document_ids_threaded_to_dense_and_sparse(self, monkeypatch):
        import retrieval.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "embed_query", _stub_embed_query)
        rows = [_chunk("c1", "doc-1"), _chunk("c2", "doc-2")]
        store = _FakeChunkStore(rows)
        settings = RagSettings(_env_file=None, graph_retrieval_enabled=False)

        outcome = await retrieve_chunks(
            "q",
            settings=settings,
            chunk_store_factory=_factory(store),
            entity_store_factory=_factory(object()),
            document_ids=["doc-1"],
        )

        assert store.dense_calls == [["doc-1"]]
        assert store.sparse_calls == [["doc-1"]]
        assert [r.chunk.id for r in outcome.fused] == ["c1"]

    async def test_none_document_ids_is_unrestricted(self, monkeypatch):
        import retrieval.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "embed_query", _stub_embed_query)
        rows = [_chunk("c1", "doc-1"), _chunk("c2", "doc-2")]
        store = _FakeChunkStore(rows)
        settings = RagSettings(_env_file=None, graph_retrieval_enabled=False)

        outcome = await retrieve_chunks(
            "q",
            settings=settings,
            chunk_store_factory=_factory(store),
            entity_store_factory=_factory(object()),
            document_ids=None,
        )

        assert store.dense_calls == [None]
        assert {r.chunk.id for r in outcome.fused} == {"c1", "c2"}
