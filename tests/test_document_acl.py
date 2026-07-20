"""Document-level ACL wiring: `ensure_document_container` grants default
rows on a new document (so the shared-knowledge-base default keeps working),
the `/admin/documents/{id}/acl` endpoints let an admin grant/list/revoke a
principal, and `search_documents` reads its ACL scope from a contextvar set
by `RagFlow.chat_reply` and passes it down to retrieval."""

from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage, HumanMessage

from agents.context import RagContext
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from ingestion.jobs import ensure_document_container
from storages.postgres.models import (
    AUTHENTICATED_ROLE_PRINCIPAL_ID,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
)
from storages.postgres.store import PostgresDocumentStore
from tools.documents.search import _search, document_ids_var, principal_ids_var


class ScriptedGateway:
    """Same shape as `tests/test_guardrails.py`'s stub, plus recording the
    `search_documents` contextvars' values as seen at each `chat` call — the
    2-layer router (stubbed to degrade to search_documents-only by the
    `_no_real_tool_routing_by_default` autouse fixture) always binds at
    least that one tool, so round 0 reaches this gateway."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.principal_ids_at_call = []
        self.document_ids_at_call = []

    async def chat(self, messages, **kwargs):
        self.principal_ids_at_call.append(principal_ids_var.get())
        self.document_ids_at_call.append(document_ids_var.get())
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def test_chat_reply_sets_search_principal_ids_contextvar_from_context():
    gateway = ScriptedGateway([AIMessage(content="final answer")])
    state = RagState(messages=[HumanMessage(content="hello")])
    context = RagContext(principal_ids=[(DocumentAclPrincipalType.USER, "99")])
    flow = RagFlow(state, context, gateway=gateway)
    await flow.chat_reply()

    assert gateway.principal_ids_at_call == [[(DocumentAclPrincipalType.USER, "99")]]


async def test_chat_reply_leaves_contextvar_unset_by_default():
    gateway = ScriptedGateway([AIMessage(content="final answer")])
    state = RagState(messages=[HumanMessage(content="hello")])
    context = RagContext()
    flow = RagFlow(state, context, gateway=gateway)
    await flow.chat_reply()

    assert gateway.principal_ids_at_call == [None]
    assert gateway.document_ids_at_call == [None]


async def test_chat_reply_sets_search_document_ids_contextvar_from_context():
    """The web "Document" header dropdown scopes retrieval to `context.
    document_ids`, threaded the same way `principal_ids` is."""
    gateway = ScriptedGateway([AIMessage(content="final answer")])
    state = RagState(messages=[HumanMessage(content="hello")])
    context = RagContext(document_ids=["doc-1", "doc-2"])
    flow = RagFlow(state, context, gateway=gateway)
    await flow.chat_reply()

    assert gateway.document_ids_at_call == [["doc-1", "doc-2"]]


async def test_ensure_document_container_grants_authenticated_role_only_by_default(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as session:
        store = PostgresDocumentStore(session)
        document = await ensure_document_container(
            title="CLI doc",
            collection_id=None,
            document_store=store,
        )
        acl_rows = await store.list_acl(document.id)

    assert len(acl_rows) == 1
    assert acl_rows[0].principal_type == DocumentAclPrincipalType.ROLE
    assert acl_rows[0].principal_id == AUTHENTICATED_ROLE_PRINCIPAL_ID


async def test_ensure_document_container_also_grants_owner_when_given(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresDocumentStore(session)
        document = await ensure_document_container(
            title="API doc",
            collection_id=None,
            document_store=store,
            owner_user_id="42",
        )
        acl_rows = await store.list_acl(document.id)

    grants = {(row.principal_type, row.principal_id) for row in acl_rows}
    assert grants == {
        (DocumentAclPrincipalType.ROLE, AUTHENTICATED_ROLE_PRINCIPAL_ID),
        (DocumentAclPrincipalType.USER, "42"),
    }


async def _seed_document(db_session_factory) -> str:
    async with db_session_factory() as session:
        document = Document(source_uri="/files/policy-doc", title="Policy")
        session.add(document)
        await session.commit()
        await session.refresh(document)
        return document.id


async def test_admin_can_grant_list_and_revoke_acl(client, admin_headers, db_session_factory):
    document_id = await _seed_document(db_session_factory)

    grant_response = await client.post(
        f"/admin/documents/{document_id}/acl",
        json={"principal_type": "user", "principal_id": "7"},
        headers=admin_headers,
    )
    assert grant_response.status_code == 201
    acl_id = grant_response.json()["id"]
    assert grant_response.json()["principal_id"] == "7"

    list_response = await client.get(f"/admin/documents/{document_id}/acl", headers=admin_headers)
    assert list_response.status_code == 200
    assert [row["id"] for row in list_response.json()["items"]] == [acl_id]

    revoke_response = await client.delete(
        f"/admin/documents/{document_id}/acl/{acl_id}", headers=admin_headers
    )
    assert revoke_response.status_code == 204

    list_after = await client.get(f"/admin/documents/{document_id}/acl", headers=admin_headers)
    assert list_after.json()["items"] == []


async def test_grant_acl_404s_for_unknown_document(client, admin_headers):
    response = await client.post(
        "/admin/documents/does-not-exist/acl",
        json={"principal_type": "user", "principal_id": "7"},
        headers=admin_headers,
    )
    assert response.status_code == 404


async def test_revoke_acl_404s_for_grant_not_on_this_document(
    client, admin_headers, db_session_factory
):
    document_a = await _seed_document(db_session_factory)
    async with db_session_factory() as session:
        other = Document(source_uri="/files/other-doc", title="Other")
        session.add(other)
        await session.commit()
        await session.refresh(other)
        acl = DocumentAcl(
            document_id=other.id, principal_type=DocumentAclPrincipalType.USER, principal_id="1"
        )
        session.add(acl)
        await session.commit()
        await session.refresh(acl)

    response = await client.delete(
        f"/admin/documents/{document_a}/acl/{acl.id}", headers=admin_headers
    )
    assert response.status_code == 404


async def test_acl_endpoints_require_admin(client, auth_headers, db_session_factory):
    document_id = await _seed_document(db_session_factory)

    response = await client.get(f"/admin/documents/{document_id}/acl", headers=auth_headers)
    assert response.status_code == 403


async def _stub_embed_query(query):
    """The pipeline embeds the query once and shares that vector across channels;
    the channels themselves are stubbed here, so any vector will do — this just
    keeps the suite off a real model load."""
    return [0.1, 0.2, 0.3]


def _dense_search_provider(captured):
    async def _fake_dense_search(
        query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
    ):
        captured["dense_principal_ids"] = principal_ids
        captured["dense_document_ids"] = document_ids
        return []

    return _fake_dense_search


def _chunk_store_provider(captured):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def sparse_search(self, *, query, limit, principal_ids=None, document_ids=None):
                captured["sparse_principal_ids"] = principal_ids
                captured["sparse_document_ids"] = document_ids
                return []

        yield _Store()

    return cm


def _document_store_provider():
    @asynccontextmanager
    async def cm():
        class _Store:
            async def get(self, document_id):
                return None

        yield _Store()

    return cm


def _entity_store_provider():
    @asynccontextmanager
    async def cm():
        yield object()  # graph_search is monkeypatched, so the store is unused

    return cm


def _graph_search_provider(captured):
    async def _fake_graph_search(
        query, *, entity_store, principal_ids=None, document_ids=None, **kwargs
    ):
        captured["graph_principal_ids"] = principal_ids
        captured["graph_document_ids"] = document_ids
        return []

    return _fake_graph_search


class _StubReranker:
    async def rerank(self, query, candidates, top_k):
        from retrieval.rerank import RerankOutcome

        return RerankOutcome(results=[], reranked=False)


def _patch_search_providers(monkeypatch, captured):
    # The channels + reranker live in the shared core (`retrieval.pipeline`)
    # that `_search` delegates to; the store providers stay on the tool module.
    monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
    monkeypatch.setattr("retrieval.pipeline.dense_search", _dense_search_provider(captured))
    monkeypatch.setattr("retrieval.pipeline.graph_search", _graph_search_provider(captured))
    monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: _StubReranker())
    monkeypatch.setattr("tools.documents.search.get_chunk_store", _chunk_store_provider(captured))
    monkeypatch.setattr("tools.documents.search.get_document_store", _document_store_provider())
    monkeypatch.setattr("tools.documents.search.get_entity_store", _entity_store_provider())


async def test_search_documents_passes_contextvar_principal_ids_to_retrieval(monkeypatch):
    captured = {}
    _patch_search_providers(monkeypatch, captured)

    token = principal_ids_var.set([(DocumentAclPrincipalType.USER, "7")])
    try:
        await _search("q")
    finally:
        principal_ids_var.reset(token)

    assert captured["dense_principal_ids"] == [(DocumentAclPrincipalType.USER, "7")]
    assert captured["sparse_principal_ids"] == [(DocumentAclPrincipalType.USER, "7")]
    assert captured["graph_principal_ids"] == [(DocumentAclPrincipalType.USER, "7")]


async def test_search_documents_defaults_to_unscoped_when_contextvar_unset(monkeypatch):
    captured = {}
    _patch_search_providers(monkeypatch, captured)

    await _search("q")

    assert captured["dense_principal_ids"] is None
    assert captured["sparse_principal_ids"] is None
    assert captured["graph_principal_ids"] is None
    assert captured["dense_document_ids"] is None
    assert captured["sparse_document_ids"] is None
    assert captured["graph_document_ids"] is None


async def test_search_documents_passes_contextvar_document_ids_to_retrieval(monkeypatch):
    """The web "Document" header dropdown's selection reaches every
    retrieval channel, the same way `principal_ids` does."""
    captured = {}
    _patch_search_providers(monkeypatch, captured)

    token = document_ids_var.set(["doc-1", "doc-2"])
    try:
        await _search("q")
    finally:
        document_ids_var.reset(token)

    assert captured["dense_document_ids"] == ["doc-1", "doc-2"]
    assert captured["sparse_document_ids"] == ["doc-1", "doc-2"]
    assert captured["graph_document_ids"] == ["doc-1", "doc-2"]


async def test_search_documents_skips_graph_channel_when_disabled(monkeypatch):
    from settings import RagSettings

    captured = {}
    _patch_search_providers(monkeypatch, captured)
    monkeypatch.setattr(
        "tools.documents.search.get_settings",
        lambda: RagSettings(_env_file=None, graph_retrieval_enabled=False),
    )

    await _search("q")

    # Dense + sparse still ran; the graph channel was never invoked.
    assert "dense_principal_ids" in captured
    assert "graph_principal_ids" not in captured
