"""Tests for the 2-layer tool router: RouterModule (Layer 1b confirmation)
and ToolRouter's select_tools orchestration (Layer 1a domain-vector-search +
Layer 1b confirmation + Layer 2 tool-vector-search) — no per-task domain
allowlist, every call searches the full ToolDomain taxonomy unless an
explicit raw_tool_names override bypasses routing entirely. Gateway,
embeddings, and both catalog stores are all stubbed — no real models, DB,
or network."""

from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ai_gateway import GatewayError
from agents.context import RagContext
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from modules.router import (
    RouterInput,
    RouterModule,
    RouterOutput,
    ToolDomainChoice,
    default_router_config,
)
from retrieval.fuse import FusedResult
from retrieval.rerank import RerankOutcome
from settings import RagSettings
from storages.postgres.models import Chunk
from tool_names import DomainToolName, ToolDomain
from tools.documents.search import _RETRIEVAL_CONFIDENCE_SCORE, _search
from tools.router import (
    _ROUTER_DEGRADED_SCORE,
    CATEGORY_NOT_SUPPORTED_NOTICE,
    RouterDegradedCause,
    ToolRouter,
)

_DATA = ToolDomain.DATA.value


class _StreamChunk:
    def __init__(self, text=None, tool_calls=None, truncated=False):
        self.text = text
        self.tool_calls = tool_calls
        self.truncated = truncated


class ScriptedGateway:
    """Returns scripted replies in order; records each call's kwargs."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def stream(self, messages, **kwargs):
        # Round > 0 of the tool loop streams (`RagFlow._stream_round`) —
        # only exercised by the multi-round tests below.
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply.content:
            yield _StreamChunk(text=reply.content)
        yield _StreamChunk(tool_calls=getattr(reply, "tool_calls", None) or [])


async def _embed(_text: str):
    return [1.0, 0.0]


def _domain_catalog_provider(candidate_domain_ids):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def enabled_domain_ids(self, allowed_domain_ids):
                return [g for g in candidate_domain_ids if g in allowed_domain_ids]

        yield _Store()

    return cm


def _boom_domain_catalog_provider():
    @asynccontextmanager
    async def cm():
        class _Store:
            async def enabled_domain_ids(self, allowed_domain_ids):
                raise RuntimeError("db down")

        yield _Store()

    return cm


def _domain_aware_tool_catalog_provider(names_by_domain: dict[str, list[str]]):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, domain_id, embedding, limit):
                return list(names_by_domain.get(domain_id, []))[:limit]

        yield _Store()

    return cm


def _tool_catalog_provider(names):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, domain_id, embedding, limit):
                return list(names)[:limit]

        yield _Store()

    return cm


def _boom_tool_catalog_provider():
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, domain_id, embedding, limit):
                raise RuntimeError("db down")

        yield _Store()

    return cm


@pytest.fixture
def known_settings(monkeypatch):
    """Force known settings so a developer's .env can't change thresholds
    under the tests."""
    settings = RagSettings(_env_file=None)
    monkeypatch.setattr("tools.router.get_rag_settings", lambda: settings)
    return settings


def _stub_layers(monkeypatch, *, domain_candidates, tool_names):
    monkeypatch.setattr("tools.router.embed_text", _embed)
    monkeypatch.setattr(
        "tools.router.get_tool_domain_catalog_store",
        _domain_catalog_provider(domain_candidates),
    )
    monkeypatch.setattr("tools.router.get_tool_catalog_store", _tool_catalog_provider(tool_names))


class TestSelectTools:
    async def test_raw_tool_names_override_bypasses_routing(self, known_settings):
        gw = ScriptedGateway([])
        selection = await ToolRouter(gateway=gw).select_tools(
            query="q", raw_tool_names=["query_data"]
        )
        assert [t.name for t in selection.tools] == [
            "query_data",
            DomainToolName.SEARCH_DOCUMENTS.value,
        ]
        assert selection.notice is None
        assert gw.calls == []  # short-circuits before any router call

    async def test_routing_status_emitted_for_real_routing_but_not_the_bypass(
        self, known_settings, monkeypatch
    ):
        import tools.router as router_module

        emitted = []
        monkeypatch.setattr(router_module, "emit_status", lambda stage, **f: emitted.append(stage))

        # Raw-name bypass does no routing work: no SELECTING_TOOLS status.
        await ToolRouter(gateway=ScriptedGateway([])).select_tools(
            query="q", raw_tool_names=["query_data"]
        )
        assert emitted == []

        # Real routing (even when it degrades) emits SELECTING_TOOLS before Layer 1.
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        await ToolRouter(gateway=gw).select_tools(query="how many orders were placed?")
        assert emitted == [router_module.StatusStage.SELECTING_TOOLS]

    async def test_happy_path_narrows_and_always_appends_search_documents(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        selection = await ToolRouter(gateway=gw).select_tools(query="how many orders?")
        assert [t.name for t in selection.tools] == [
            "query_data",
            DomainToolName.SEARCH_DOCUMENTS.value,
        ]
        assert selection.notice is None

    async def test_no_domain_candidates_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        # Layer 1a finds nothing (empty/unsynced domain catalog) — Layer 1b
        # (RouterModule) is never even called.
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=["query_data"])
        gw = ScriptedGateway([])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE
        assert gw.calls == []

    async def test_domain_catalog_error_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store", _boom_domain_catalog_provider()
        )
        gw = ScriptedGateway([])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_low_confidence_confirmation_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="hard", domain_id=_DATA, confidence=0.2)])
        selection = await ToolRouter(gateway=gw).select_tools(
            query="derive a closed form for a 3xn domino tiling"
        )
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_high_confidence_routes(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="clear", domain_id=_DATA, confidence=0.95)])
        selection = await ToolRouter(gateway=gw).select_tools(query="how many orders?")
        assert [t.name for t in selection.tools] == [
            "query_data",
            DomainToolName.SEARCH_DOCUMENTS.value,
        ]

    async def test_null_domain_returns_not_supported_notice(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=None)])
        selection = await ToolRouter(gateway=gw).select_tools(query="what can you do?")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_hallucinated_domain_id_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="astrology")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_empty_layer2_retrieval_falls_back_to_search_documents_only(
        self, known_settings, monkeypatch
    ):
        # Layer 1 confirms a domain, Layer 2 finds nothing within it — bind
        # only search_documents, no notice (its presence is the signal).
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=[])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice is None

    async def test_layer2_catalog_error_falls_back_to_search_documents_only(
        self, known_settings, monkeypatch
    ):
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store",
            _domain_catalog_provider([_DATA]),
        )
        monkeypatch.setattr("tools.router.get_tool_catalog_store", _boom_tool_catalog_provider())
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice is None

    async def test_router_gateway_error_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([GatewayError("no tool-capable model")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE


def _capture_router_scores(monkeypatch):
    scores = []
    monkeypatch.setattr(
        "tools.router.score_current_trace",
        lambda **kwargs: scores.append(kwargs),
    )
    return scores


class TestRouterDegradedSignal:
    """The `router_degraded` canary fires only on infrastructure failures, not
    on a correct "no domain fits" verdict (see `_ROUTER_DEGRADED_SCORE`)."""

    def _degraded(self, scores):
        return [s for s in scores if s["name"] == _ROUTER_DEGRADED_SCORE]

    async def test_domain_catalog_error_chirps(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store", _boom_domain_catalog_provider()
        )
        await ToolRouter(gateway=ScriptedGateway([])).select_tools(query="q")
        degraded = self._degraded(scores)
        assert len(degraded) == 1
        assert degraded[0]["value"] == RouterDegradedCause.DOMAIN_CATALOG_ERROR
        assert degraded[0]["data_type"] == "CATEGORICAL"

    async def test_confirmation_gateway_error_chirps(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([GatewayError("no tool-capable model")])
        await ToolRouter(gateway=gw).select_tools(query="q")
        degraded = self._degraded(scores)
        assert len(degraded) == 1
        assert degraded[0]["value"] == RouterDegradedCause.CONFIRM_UNAVAILABLE

    async def test_layer2_catalog_error_chirps(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store",
            _domain_catalog_provider([_DATA]),
        )
        monkeypatch.setattr("tools.router.get_tool_catalog_store", _boom_tool_catalog_provider())
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        await ToolRouter(gateway=gw).select_tools(query="q")
        degraded = self._degraded(scores)
        assert len(degraded) == 1
        assert degraded[0]["value"] == RouterDegradedCause.TOOL_CATALOG_ERROR

    async def test_correct_null_verdict_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=None)])
        await ToolRouter(gateway=gw).select_tools(query="what can you do?")
        assert self._degraded(scores) == []

    async def test_low_confidence_verdict_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="hard", domain_id=_DATA, confidence=0.2)])
        await ToolRouter(gateway=gw).select_tools(query="derive a closed form")
        assert self._degraded(scores) == []

    async def test_clean_empty_candidates_does_not_chirp(self, known_settings, monkeypatch):
        # Embedding worked, no domain scored — indistinguishable from a genuinely
        # off-topic query, so it's a correct verdict, not an infra failure.
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=["query_data"])
        await ToolRouter(gateway=ScriptedGateway([])).select_tools(query="q")
        assert self._degraded(scores) == []

    async def test_happy_path_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway([RouterOutput(reasoning="clear", domain_id=_DATA, confidence=0.95)])
        await ToolRouter(gateway=gw).select_tools(query="how many orders?")
        assert self._degraded(scores) == []


class TestRouterModule:
    def test_render_input_lists_taxonomy_and_query(self):
        module = RouterModule(default_router_config(None), gateway=ScriptedGateway([]))
        text = module.render_input(
            RouterInput(
                query="how many orders?",
                domains=[
                    ToolDomainChoice(domain_id=_DATA, description="curated business data views")
                ],
            )
        )
        assert f"- {_DATA}: curated business data views" in text
        assert "how many orders?" in text

    async def test_run_returns_chosen_domain(self):
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=_DATA)])
        module = RouterModule(default_router_config(None), gateway=gw)
        out = await module.run(
            RouterInput(query="q", domains=[ToolDomainChoice(domain_id=_DATA, description="d")])
        )
        assert out.domain_id == _DATA


class TestFlowIntegration:
    async def test_chat_binds_only_the_routed_raw_tools(self, known_settings, monkeypatch):
        # Router picks data, catalog returns query_data →
        # the tool-loop call must bind [query_data, search_documents]
        # directly, never a domain tool name.
        _stub_layers(monkeypatch, domain_candidates=[_DATA], tool_names=["query_data"])
        gw = ScriptedGateway(
            [
                RouterOutput(reasoning="r", domain_id=_DATA),
                AIMessage(content="done"),
                # Round 0's routing matched a domain, so the no-tool-calls
                # reply above goes through verify_and_route (a RouterModule
                # call with draft_answer set) before being accepted.
                RouterOutput(reasoning="fine", complete=True),
            ]
        )
        state = RagState(messages=[HumanMessage(content="how many orders were placed?")])
        # No raw_tool_names override — always full-catalog routing.
        await RagFlow(state, RagContext(), gateway=gw).chat_reply()

        # calls[0] = router confirmation (no tools bound); calls[1] = tool-loop round 0;
        # calls[2] = verify (no tools bound).
        assert "tools" not in gw.calls[0]
        bound = [t.name for t in gw.calls[1]["tools"]]
        assert bound == ["query_data", DomainToolName.SEARCH_DOCUMENTS.value]
        assert "tools" not in gw.calls[2]
        # No "not supported" notice injected on the happy path.
        assert not any(
            isinstance(m, SystemMessage) and m.content == CATEGORY_NOT_SUPPORTED_NOTICE
            for m in gw.calls[1]["messages"]
        )

    async def test_attached_image_stub_stripped_from_model_facing_history(
        self, known_settings, monkeypatch
    ):
        # A prior turn's persisted `![attached image](...)` stub (added by
        # `api.service.build_chat_state_and_context` via
        # `agents.context.attach_image_stub`) must never reach the model as
        # visible text in a later turn — it's not a `search_documents`
        # citation, and echoing it back confused models into treating it as
        # a bogus source (see agents/context.py's `strip_attached_image_stub`).
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=[])
        gw = ScriptedGateway([AIMessage(content="You're welcome!")])
        state = RagState(
            messages=[
                HumanMessage(content="what is this?\n\n![attached image](/files/abc123)"),
                AIMessage(content="It looks like a screenshot."),
                HumanMessage(content="thanks"),
            ]
        )
        await RagFlow(state, RagContext(), gateway=gw).chat_reply()

        sent_texts = [m.content for m in gw.calls[0]["messages"] if isinstance(m, HumanMessage)]
        assert sent_texts == ["what is this?", "thanks"]
        # Persisted state is untouched — the stub survives for history/thumbnail rendering.
        assert state.messages[0].content == "what is this?\n\n![attached image](/files/abc123)"

    async def test_chat_injects_notice_when_no_domain_found(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=[])
        gw = ScriptedGateway([AIMessage(content="I can't help with that specifically, but...")])
        state = RagState(messages=[HumanMessage(content="write me a poem about spreadsheets")])
        await RagFlow(state, RagContext(), gateway=gw).chat_reply()

        # Only one real call (no router call — Layer 1a found no candidates)
        # and it must carry the notice plus search_documents-only tools.
        assert len(gw.calls) == 1
        bound = [t.name for t in gw.calls[0]["tools"]]
        assert bound == [DomainToolName.SEARCH_DOCUMENTS.value]
        assert any(
            isinstance(m, SystemMessage) and m.content == CATEGORY_NOT_SUPPORTED_NOTICE
            for m in gw.calls[0]["messages"]
        )

    async def test_multi_round_agent_loop_routes_different_domains_then_verifies(
        self, known_settings, monkeypatch
    ):
        # A query needing two different domains' tools in sequence: round 0
        # routes to MATH and calls calculate; round 1 re-routes (seeing
        # round 0's result) to CALENDAR and calls current_datetime; round 2
        # finds nothing left to route, and the final answer passes verify
        # before chat_reply returns it. This is the fix for "only one
        # domain's tools ever get bound for the whole turn."
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store",
            _domain_catalog_provider([ToolDomain.MATH.value, ToolDomain.CALENDAR.value]),
        )
        monkeypatch.setattr(
            "tools.router.get_tool_catalog_store",
            _domain_aware_tool_catalog_provider(
                {
                    ToolDomain.MATH.value: ["calculate"],
                    ToolDomain.CALENDAR.value: ["current_datetime"],
                }
            ),
        )
        gw = ScriptedGateway(
            [
                RouterOutput(reasoning="needs math", domain_id=ToolDomain.MATH.value),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "calculate", "args": {"expression": "12 * 7"}, "id": "c1"}
                    ],
                ),
                RouterOutput(reasoning="needs today's date", domain_id=ToolDomain.CALENDAR.value),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "current_datetime", "args": {}, "id": "c2"}],
                ),
                RouterOutput(reasoning="nothing left to look up", domain_id=None),
                AIMessage(content="12 * 7 is 84, and I've got today's date too."),
                # Merged verify_and_route call (a RouterModule call with
                # draft_answer set) — one round-trip, not a separate verify.
                RouterOutput(reasoning="both parts answered", complete=True),
            ]
        )
        state = RagState(messages=[HumanMessage(content="What's 12 * 7, and what's today's date?")])
        produced = await RagFlow(state, RagContext(), gateway=gw).chat_reply()

        # calls: 0=classify r0, 1=r0 model, 2=classify r1, 3=r1 model,
        # 4=classify r2, 5=r2 model, 6=verify.
        assert len(gw.calls) == 7
        round0_tools = [t.name for t in gw.calls[1]["tools"]]
        round1_tools = [t.name for t in gw.calls[3]["tools"]]
        # Each round bound only the domain it routed to that round, plus
        # search_documents — never both domains at once, and never stuck
        # on round 0's domain once round 0's tool had run.
        assert round0_tools == ["calculate", DomainToolName.SEARCH_DOCUMENTS.value]
        assert round1_tools == ["current_datetime", DomainToolName.SEARCH_DOCUMENTS.value]
        tool_messages = [m for m in produced if isinstance(m, ToolMessage)]
        assert [m.name for m in tool_messages] == ["calculate", "current_datetime"]
        assert "84" in tool_messages[0].content
        # Verify saw both rounds' results, not just the latest one.
        assert "calculate" in gw.calls[6]["messages"][-1].content
        assert "current_datetime" in gw.calls[6]["messages"][-1].content

    async def test_verify_rejects_incomplete_draft_and_loop_continues(
        self, known_settings, monkeypatch
    ):
        # Round 0 calls MATH's tool; round 1 tries to stop with only half
        # the request done. The merged verify_and_route call rejects that
        # draft AND picks CALENDAR as the next domain in the SAME LLM call
        # (no separate reclassify) — round 2 uses those tools directly, with
        # no classify call of its own.
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store",
            _domain_catalog_provider([ToolDomain.MATH.value, ToolDomain.CALENDAR.value]),
        )
        monkeypatch.setattr(
            "tools.router.get_tool_catalog_store",
            _domain_aware_tool_catalog_provider(
                {
                    ToolDomain.MATH.value: ["calculate"],
                    ToolDomain.CALENDAR.value: ["current_datetime"],
                }
            ),
        )
        gw = ScriptedGateway(
            [
                RouterOutput(reasoning="needs math", domain_id=ToolDomain.MATH.value),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "calculate", "args": {"expression": "12 * 7"}, "id": "c1"}
                    ],
                ),
                RouterOutput(reasoning="nothing obviously left yet", domain_id=None),
                # Round 1 (streamed): model stops after only the math part.
                AIMessage(content="12 * 7 is 84."),
                # Merged verify_and_route call: rejects the draft AND picks
                # CALENDAR as the next domain, in one round-trip.
                RouterOutput(
                    reasoning="the date part is still missing",
                    domain_id=ToolDomain.CALENDAR.value,
                    complete=False,
                ),
                # Round 2 uses that domain's tools directly — no classify
                # call of its own.
                AIMessage(
                    content="",
                    tool_calls=[{"name": "current_datetime", "args": {}, "id": "c2"}],
                ),
                RouterOutput(reasoning="nothing left", domain_id=None),
                AIMessage(content="12 * 7 is 84, and today's date is also included."),
                RouterOutput(reasoning="now complete", complete=True),
            ]
        )
        state = RagState(messages=[HumanMessage(content="What's 12 * 7, and what's today's date?")])
        produced = await RagFlow(state, RagContext(), gateway=gw).chat_reply()

        # 9 calls, not 10 — the merged verify_and_route call replaces what
        # would otherwise be a standalone verify plus a fresh reclassify.
        assert len(gw.calls) == 9
        # Round 2 (index 5) bound CALENDAR's tool directly from the merged
        # call's own pick — no separate classify call preceded it.
        round2_tools = [t.name for t in gw.calls[5]["tools"]]
        assert round2_tools == ["current_datetime", DomainToolName.SEARCH_DOCUMENTS.value]
        tool_messages = [m for m in produced if isinstance(m, ToolMessage)]
        assert [m.name for m in tool_messages] == ["calculate", "current_datetime"]
        final = produced[-1]
        assert isinstance(final, AIMessage)
        assert final.content == "12 * 7 is 84, and today's date is also included."
        # The rejected draft was kept in the transcript (it was already
        # streamed to the client) alongside a nudge explaining why.
        rejected_draft = next(
            m for m in produced if isinstance(m, AIMessage) and m.content == "12 * 7 is 84."
        )
        assert rejected_draft is not None


def _fake_chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, document_id="doc-1", ordinal=0, text=f"text {chunk_id}")


def _chunk_store_provider(sparse_results):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def sparse_search(self, *, query, limit, principal_ids=None, document_ids=None):
                return sparse_results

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


class _StubReranker:
    """Stands in for `get_reranker()` — returns a scripted `RerankOutcome`
    so the test controls whether a real cross-encoder pass "happened"
    without loading any model."""

    def __init__(self, outcome):
        self.outcome = outcome

    async def rerank(self, query, candidates, top_k):
        return self.outcome


class TestRetrievalConfidenceScore:
    """`search_documents` reports its top reranked result's score as a
    `retrieval_confidence` trace score — observability plumbing only (see
    `_RETRIEVAL_CONFIDENCE_SCORE`), no escalation/routing behavior depends
    on it."""

    def _stub_search_infra(self, monkeypatch, *, outcome):
        monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
        monkeypatch.setattr("retrieval.pipeline.dense_search", _empty_dense_search)
        monkeypatch.setattr(
            "tools.documents.search.get_chunk_store", _chunk_store_provider(sparse_results=[])
        )
        monkeypatch.setattr("tools.documents.search.get_document_store", _document_store_provider())
        monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: _StubReranker(outcome))
        monkeypatch.setattr("tools.documents.search.tracing_enabled", lambda: True)

    async def test_emits_top_score_when_reranking_ran(self, monkeypatch):
        scores = []
        monkeypatch.setattr(
            "tools.documents.search.score_current_trace",
            lambda **kwargs: scores.append(kwargs),
        )
        results = [
            FusedResult(chunk=_fake_chunk("c1"), rrf_score=0.87),
            FusedResult(chunk=_fake_chunk("c2"), rrf_score=0.12),
        ]
        self._stub_search_infra(monkeypatch, outcome=RerankOutcome(results=results, reranked=True))

        await _search("q")

        confidence = [s for s in scores if s["name"] == _RETRIEVAL_CONFIDENCE_SCORE]
        assert len(confidence) == 1
        assert confidence[0]["value"] == 0.87
        assert confidence[0]["data_type"] == "NUMERIC"

    async def test_no_score_on_degraded_rrf_fallback(self, monkeypatch):
        scores = []
        monkeypatch.setattr(
            "tools.documents.search.score_current_trace",
            lambda **kwargs: scores.append(kwargs),
        )
        results = [FusedResult(chunk=_fake_chunk("c1"), rrf_score=0.87)]
        self._stub_search_infra(monkeypatch, outcome=RerankOutcome(results=results, reranked=False))

        await _search("q")

        confidence = [s for s in scores if s["name"] == _RETRIEVAL_CONFIDENCE_SCORE]
        assert confidence == []

    async def test_no_score_when_no_results(self, monkeypatch):
        scores = []
        monkeypatch.setattr(
            "tools.documents.search.score_current_trace",
            lambda **kwargs: scores.append(kwargs),
        )
        self._stub_search_infra(monkeypatch, outcome=RerankOutcome(results=[], reranked=False))

        await _search("q")

        confidence = [s for s in scores if s["name"] == _RETRIEVAL_CONFIDENCE_SCORE]
        assert confidence == []


class TestConfidenceGating:
    """`search_documents` prefixes a caution note (and emits a
    `retrieval_low_confidence` score) when the top reranked score is below
    `RagSettings.retrieval_min_confidence` — and does nothing when the
    threshold is unset (the default) or the score clears it."""

    def _stub(self, monkeypatch, *, top_score, min_confidence):
        from settings import RagSettings

        monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
        monkeypatch.setattr("retrieval.pipeline.dense_search", _empty_dense_search)
        monkeypatch.setattr(
            "tools.documents.search.get_chunk_store", _chunk_store_provider(sparse_results=[])
        )
        monkeypatch.setattr("tools.documents.search.get_document_store", _document_store_provider())
        monkeypatch.setattr(
            "retrieval.pipeline.get_reranker",
            lambda: _StubReranker(
                RerankOutcome(
                    results=[FusedResult(chunk=_fake_chunk("c1"), rrf_score=top_score)],
                    reranked=True,
                )
            ),
        )
        monkeypatch.setattr("tools.documents.search.tracing_enabled", lambda: True)
        monkeypatch.setattr(
            "tools.documents.search.get_settings",
            lambda: RagSettings(_env_file=None, retrieval_min_confidence=min_confidence),
        )
        scores = []
        monkeypatch.setattr(
            "tools.documents.search.score_current_trace",
            lambda **kwargs: scores.append(kwargs),
        )
        return scores

    async def test_low_score_prefixes_note_and_emits_score(self, monkeypatch):
        from tools.documents.search import _LOW_CONFIDENCE_NOTE, _RETRIEVAL_LOW_CONFIDENCE_SCORE

        scores = self._stub(monkeypatch, top_score=0.1, min_confidence=0.5)
        result = await _search("q")
        assert _LOW_CONFIDENCE_NOTE in result
        assert any(s["name"] == _RETRIEVAL_LOW_CONFIDENCE_SCORE for s in scores)

    async def test_high_score_no_note(self, monkeypatch):
        from tools.documents.search import _LOW_CONFIDENCE_NOTE, _RETRIEVAL_LOW_CONFIDENCE_SCORE

        scores = self._stub(monkeypatch, top_score=0.9, min_confidence=0.5)
        result = await _search("q")
        assert _LOW_CONFIDENCE_NOTE not in result
        assert not any(s["name"] == _RETRIEVAL_LOW_CONFIDENCE_SCORE for s in scores)

    async def test_disabled_by_default_even_on_low_score(self, monkeypatch):
        from tools.documents.search import _LOW_CONFIDENCE_NOTE, _RETRIEVAL_LOW_CONFIDENCE_SCORE

        scores = self._stub(monkeypatch, top_score=0.01, min_confidence=None)
        result = await _search("q")
        assert _LOW_CONFIDENCE_NOTE not in result
        assert not any(s["name"] == _RETRIEVAL_LOW_CONFIDENCE_SCORE for s in scores)


class TestRetrievalLimitsAreConfig:
    """The per-channel candidate caps (`retrieval_dense_limit`,
    `retrieval_sparse_limit`, `retrieval_rerank_top_k`) are read from
    RagSettings, so they're tunable for latency/recall without a code change."""

    async def test_settings_drive_channel_limits(self, monkeypatch):
        dense_limits: list[int] = []
        sparse_limits: list[int] = []

        async def _recording_dense(
            query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
        ):
            dense_limits.append(limit)
            return []

        @asynccontextmanager
        async def _chunk_cm():
            class _Store:
                async def sparse_search(
                    self, *, query, limit, principal_ids=None, document_ids=None
                ):
                    sparse_limits.append(limit)
                    return []

            yield _Store()

        @asynccontextmanager
        async def _entity_cm():
            yield object()  # graph disabled below, so it's never queried

        class _RecordingReranker:
            def __init__(self):
                self.top_k: int | None = None

            async def rerank(self, query, candidates, top_k):
                self.top_k = top_k
                return RerankOutcome(results=[], reranked=False)

        reranker = _RecordingReranker()
        monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
        monkeypatch.setattr("retrieval.pipeline.dense_search", _recording_dense)
        monkeypatch.setattr("tools.documents.search.get_chunk_store", _chunk_cm)
        monkeypatch.setattr("tools.documents.search.get_entity_store", _entity_cm)
        monkeypatch.setattr("tools.documents.search.get_document_store", _document_store_provider())
        monkeypatch.setattr("retrieval.pipeline.get_reranker", lambda: reranker)
        monkeypatch.setattr("tools.documents.search.tracing_enabled", lambda: False)
        # graph + expansion off so the only dense search is the original query.
        monkeypatch.setattr(
            "tools.documents.search.get_settings",
            lambda: RagSettings(
                _env_file=None,
                graph_retrieval_enabled=False,
                query_expansion_enabled=False,
                retrieval_dense_limit=7,
                retrieval_sparse_limit=9,
                retrieval_rerank_top_k=3,
            ),
        )

        await _search("q")

        assert dense_limits == [7]
        assert sparse_limits == [9]
        assert reranker.top_k == 3


class TestQueryExpansion:
    """`_expand_query` turns a QueryExpansionModule output into the extra query
    strings `_search` dense-searches alongside the original (capped, HyDE
    appended, original de-duped), and is best-effort on failure."""

    def _fake_module(self, output):
        class _Fake:
            def __init__(self, *a, **k):
                pass

            async def run(self, data):
                return output

        return _Fake

    async def test_caps_dedupes_and_appends_hyde(self, monkeypatch):
        from settings import RagSettings
        from modules.query_expansion import QueryExpansionOutput
        from tools.documents import search as search_module

        output = QueryExpansionOutput(
            queries=["alt one", "alt two", "alt three", "alt four", "q"],
            hypothetical_document="a hypothetical answer passage",
        )
        monkeypatch.setattr(search_module, "QueryExpansionModule", self._fake_module(output))
        extras = await search_module._expand_query(
            "q", RagSettings(_env_file=None, query_expansion_max_queries=3, hyde_enabled=True)
        )
        # 3 alternates (capped, "q" itself filtered out) + the HyDE passage.
        assert extras == ["alt one", "alt two", "alt three", "a hypothetical answer passage"]

    async def test_hyde_off_omits_passage(self, monkeypatch):
        from settings import RagSettings
        from modules.query_expansion import QueryExpansionOutput
        from tools.documents import search as search_module

        output = QueryExpansionOutput(queries=["alt one"], hypothetical_document="passage")
        monkeypatch.setattr(search_module, "QueryExpansionModule", self._fake_module(output))
        extras = await search_module._expand_query(
            "q", RagSettings(_env_file=None, hyde_enabled=False)
        )
        assert extras == ["alt one"]

    async def test_disabled_returns_empty(self, monkeypatch):
        from settings import RagSettings
        from tools.documents import search as search_module

        extras = await search_module._expand_query(
            "q", RagSettings(_env_file=None, query_expansion_enabled=False)
        )
        assert extras == []

    async def test_expansion_failure_falls_back_to_original(self, monkeypatch):
        from settings import RagSettings
        from tools.documents import search as search_module

        class _Boom:
            def __init__(self, *a, **k):
                pass

            async def run(self, data):
                raise RuntimeError("model down")

        monkeypatch.setattr(search_module, "QueryExpansionModule", _Boom)
        extras = await search_module._expand_query("q", RagSettings(_env_file=None))
        assert extras == []

    async def test_threads_history_context_var_into_module_input(self, monkeypatch):
        """`history_context_var` (set by `RagFlow.chat_reply` before the tool
        loop, see its docstring) must reach `QueryExpansionInput.history` so
        an ambiguous follow-up can still be disambiguated inside expansion,
        not just via the calling model's own rewrite."""
        from settings import RagSettings
        from modules.query_expansion import QueryExpansionInput, QueryExpansionOutput
        from tools.documents import search as search_module

        captured: list[QueryExpansionInput] = []

        class _Fake:
            def __init__(self, *a, **k):
                pass

            async def run(self, data):
                captured.append(data)
                return QueryExpansionOutput()

        monkeypatch.setattr(search_module, "QueryExpansionModule", _Fake)
        token = search_module.history_context_var.set("Human: backup logs?\nAssistant: 6 months.")
        try:
            await search_module._expand_query("q", RagSettings(_env_file=None))
        finally:
            search_module.history_context_var.reset(token)
        assert captured[0].history == "Human: backup logs?\nAssistant: 6 months."

    async def test_no_history_context_defaults_to_empty(self, monkeypatch):
        from settings import RagSettings
        from modules.query_expansion import QueryExpansionInput, QueryExpansionOutput
        from tools.documents import search as search_module

        captured: list[QueryExpansionInput] = []

        class _Fake:
            def __init__(self, *a, **k):
                pass

            async def run(self, data):
                captured.append(data)
                return QueryExpansionOutput()

        monkeypatch.setattr(search_module, "QueryExpansionModule", _Fake)
        await search_module._expand_query("q", RagSettings(_env_file=None))
        assert captured[0].history == ""

    async def test_search_dense_searches_each_extra_query(self, monkeypatch):
        from tools.documents import search as search_module

        searched: list[str] = []

        async def _capture_dense(
            query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
        ):
            searched.append(query)
            return []

        async def _extras(query, settings):
            return ["alt query", "hyde passage"]

        monkeypatch.setattr("retrieval.pipeline.embed_query", _stub_embed_query)
        monkeypatch.setattr("retrieval.pipeline.dense_search", _capture_dense)
        monkeypatch.setattr(search_module, "_expand_query", _extras)
        monkeypatch.setattr(
            search_module, "get_chunk_store", _chunk_store_provider(sparse_results=[])
        )
        monkeypatch.setattr(search_module, "get_document_store", _document_store_provider())
        monkeypatch.setattr(
            "retrieval.pipeline.get_reranker",
            lambda: _StubReranker(RerankOutcome(results=[], reranked=False)),
        )

        await search_module._search("q")

        # Original query + both expanded queries were each dense-searched.
        assert searched == ["q", "alt query", "hyde passage"]


async def _stub_embed_query(query):
    """The pipeline embeds the query once and shares that vector across channels;
    the channels themselves are stubbed here, so any vector will do — this just
    keeps the suite off a real model load."""
    return [0.1, 0.2, 0.3]


async def _empty_dense_search(
    query, *, chunk_store, limit, principal_ids=None, document_ids=None, embedding=None
):
    return []
