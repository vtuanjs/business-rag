"""Tests for the 2-layer tool router: RouterModule (Layer 1b confirmation)
and ToolRouter's select_tools orchestration (Layer 1a domain-vector-search +
Layer 1b confirmation + Layer 2 tool-vector-search) — no per-task domain
allowlist, every call searches the full ToolDomain taxonomy unless an
explicit raw_tool_names override bypasses routing entirely. Gateway,
embeddings, and both catalog stores are all stubbed — no real models, DB,
or network."""

from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ai_gateway import GatewayError
from agents.context import TutorContext
from agents.flows.tutor_flow import TutorFlow
from agents.state import RoutingCommand, TutorState
from modules.router import (
    RouterInput,
    RouterModule,
    RouterOutput,
    ToolDomainChoice,
    default_router_config,
)
from settings import TutorSettings
from tool_names import DomainToolName
from tools.router import (
    _ROUTER_DEGRADED_SCORE,
    CATEGORY_NOT_SUPPORTED_NOTICE,
    RouterDegradedCause,
    ToolRouter,
)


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


async def _embed(_text: str):
    return [1.0, 0.0]


def _domain_catalog_provider(candidate_domain_ids):
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, allowed_domain_ids, embedding, limit):
                return [g for g in candidate_domain_ids if g in allowed_domain_ids][:limit]

        yield _Store()

    return cm


def _boom_domain_catalog_provider():
    @asynccontextmanager
    async def cm():
        class _Store:
            async def retrieve(self, *, allowed_domain_ids, embedding, limit):
                raise RuntimeError("db down")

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
    settings = TutorSettings(_env_file=None)
    monkeypatch.setattr("tools.router.get_tutor_settings", lambda: settings)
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
            query="q", raw_tool_names=["calculate", "solve_equation"]
        )
        assert [t.name for t in selection.tools] == [
            "calculate",
            "solve_equation",
            DomainToolName.ESCALATION.value,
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
            query="q", raw_tool_names=["calculate"]
        )
        assert emitted == []

        # Real routing (even when it degrades) emits SELECTING_TOOLS before Layer 1.
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        await ToolRouter(gateway=gw).select_tools(query="is 7 prime?")
        assert emitted == [router_module.StatusStage.SELECTING_TOOLS]

    async def test_happy_path_narrows_and_always_appends_escalation(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        selection = await ToolRouter(gateway=gw).select_tools(query="is 7 prime?")
        assert [t.name for t in selection.tools] == ["is_prime", DomainToolName.ESCALATION.value]
        assert selection.notice is None

    async def test_no_domain_candidates_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        # Layer 1a finds nothing (empty/unsynced domain catalog) — Layer 1b
        # (RouterModule) is never even called.
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=["is_prime"])
        gw = ScriptedGateway([])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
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
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_low_confidence_confirmation_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="hard", domain_id="math", confidence=0.2)])
        selection = await ToolRouter(gateway=gw).select_tools(
            query="derive a closed form for a 3xn domino tiling"
        )
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_high_confidence_routes(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="clear", domain_id="math", confidence=0.95)])
        selection = await ToolRouter(gateway=gw).select_tools(query="is 7 prime?")
        assert [t.name for t in selection.tools] == ["is_prime", DomainToolName.ESCALATION.value]

    async def test_null_domain_returns_not_supported_notice(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=None)])
        selection = await ToolRouter(gateway=gw).select_tools(query="what is a prime?")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_hallucinated_domain_id_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="astrology")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice == CATEGORY_NOT_SUPPORTED_NOTICE

    async def test_empty_layer2_retrieval_falls_back_to_escalation_only(
        self, known_settings, monkeypatch
    ):
        # Layer 1 confirms a domain, Layer 2 finds nothing within it — bind
        # only escalation, no notice (its presence is the signal).
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=[])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice is None

    async def test_layer2_catalog_error_falls_back_to_escalation_only(
        self, known_settings, monkeypatch
    ):
        monkeypatch.setattr("tools.router.embed_text", _embed)
        monkeypatch.setattr(
            "tools.router.get_tool_domain_catalog_store",
            _domain_catalog_provider(["math"]),
        )
        monkeypatch.setattr("tools.router.get_tool_catalog_store", _boom_tool_catalog_provider())
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
        assert selection.notice is None

    async def test_router_gateway_error_returns_not_supported_notice(
        self, known_settings, monkeypatch
    ):
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([GatewayError("no tool-capable model")])
        selection = await ToolRouter(gateway=gw).select_tools(query="q")
        assert [t.name for t in selection.tools] == [DomainToolName.ESCALATION.value]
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
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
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
            _domain_catalog_provider(["math"]),
        )
        monkeypatch.setattr("tools.router.get_tool_catalog_store", _boom_tool_catalog_provider())
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        await ToolRouter(gateway=gw).select_tools(query="q")
        degraded = self._degraded(scores)
        assert len(degraded) == 1
        assert degraded[0]["value"] == RouterDegradedCause.TOOL_CATALOG_ERROR

    async def test_correct_null_verdict_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id=None)])
        await ToolRouter(gateway=gw).select_tools(query="what is a prime?")
        assert self._degraded(scores) == []

    async def test_low_confidence_verdict_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="hard", domain_id="math", confidence=0.2)])
        await ToolRouter(gateway=gw).select_tools(query="derive a closed form")
        assert self._degraded(scores) == []

    async def test_clean_empty_candidates_does_not_chirp(self, known_settings, monkeypatch):
        # Embedding worked, no domain scored — indistinguishable from a genuinely
        # off-topic query, so it's a correct verdict, not an infra failure.
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=["is_prime"])
        await ToolRouter(gateway=ScriptedGateway([])).select_tools(query="q")
        assert self._degraded(scores) == []

    async def test_happy_path_does_not_chirp(self, known_settings, monkeypatch):
        scores = _capture_router_scores(monkeypatch)
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway([RouterOutput(reasoning="clear", domain_id="math", confidence=0.95)])
        await ToolRouter(gateway=gw).select_tools(query="is 7 prime?")
        assert self._degraded(scores) == []


class TestRouterModule:
    def test_render_input_lists_taxonomy_and_query(self):
        module = RouterModule(default_router_config(None), gateway=ScriptedGateway([]))
        text = module.render_input(
            RouterInput(
                query="is 7 prime?",
                domains=[ToolDomainChoice(domain_id="math", description="numbers and equations")],
            )
        )
        assert "- math: numbers and equations" in text
        assert "is 7 prime?" in text

    async def test_run_returns_chosen_domain(self):
        gw = ScriptedGateway([RouterOutput(reasoning="r", domain_id="math")])
        module = RouterModule(default_router_config(None), gateway=gw)
        out = await module.run(
            RouterInput(query="q", domains=[ToolDomainChoice(domain_id="math", description="d")])
        )
        assert out.domain_id == "math"


class TestFlowIntegration:
    async def test_chat_binds_only_the_routed_raw_tools(self, known_settings, monkeypatch):
        # Router picks math, catalog returns is_prime → the tool-loop call must
        # bind [is_prime, escalation] directly, never a domain tool name.
        _stub_layers(monkeypatch, domain_candidates=["math"], tool_names=["is_prime"])
        gw = ScriptedGateway(
            [
                RouterOutput(reasoning="r", domain_id="math"),
                AIMessage(content="done"),
            ]
        )
        state = TutorState(
            routing_command=RoutingCommand.CHAT,
            messages=[HumanMessage(content="is 7 prime?")],
        )
        # No raw_tool_names override — always full-catalog routing.
        await TutorFlow(state, TutorContext(), gateway=gw).chat_reply()

        # calls[0] = router confirmation (no tools bound); calls[1] = tool-loop round 0.
        assert "tools" not in gw.calls[0]
        bound = [t.name for t in gw.calls[1]["tools"]]
        assert bound == ["is_prime", DomainToolName.ESCALATION.value]
        # No "not supported" notice injected on the happy path.
        assert not any(
            isinstance(m, SystemMessage) and m.content == CATEGORY_NOT_SUPPORTED_NOTICE
            for m in gw.calls[1]["messages"]
        )

    async def test_chat_injects_notice_when_no_domain_found(self, known_settings, monkeypatch):
        _stub_layers(monkeypatch, domain_candidates=[], tool_names=[])
        gw = ScriptedGateway([AIMessage(content="I can't compute that specifically, but...")])
        state = TutorState(
            routing_command=RoutingCommand.CHAT,
            messages=[HumanMessage(content="write me a poem about integrals")],
        )
        await TutorFlow(state, TutorContext(), gateway=gw).chat_reply()

        # Only one real call (no router call — Layer 1a found no candidates)
        # and it must carry the notice plus escalation-only tools.
        assert len(gw.calls) == 1
        bound = [t.name for t in gw.calls[0]["tools"]]
        assert bound == [DomainToolName.ESCALATION.value]
        assert any(
            isinstance(m, SystemMessage) and m.content == CATEGORY_NOT_SUPPORTED_NOTICE
            for m in gw.calls[0]["messages"]
        )
