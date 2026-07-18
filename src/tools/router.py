"""2-layer orchestration for the tool router: turn a query into the concrete
set of tools to bind for that call.

There is no per-domain sub-agent to fall back to (`tools.
domain_agent`'s `ToolDomainAgent` was removed; see that module's docstring),
and there is no per-task domain allowlist either — every call searches the
*entire* `ToolDomain` taxonomy. `select_tools` always returns a
`ToolSelection` (tools to bind, plus an optional notice for the model),
chosen by:

  Layer 1a (`storages.postgres.AiToolDomain`, via `ToolDomainCatalogStore`) —
      embeds the query and runs an embedding-ranked SQL query over every
      `ToolDomain`, narrowing to `domain_retrieval_limit` candidates.
  Layer 1b (`RouterModule`) — an LLM call that confirms (or rejects) one
      candidate from that narrowed list, with a self-rated confidence.
  Layer 2 (`ToolCatalogStore`) — once a domain is confirmed, a
      `domain_id`-filtered, embedding-ranked SQL query over `ai_tools`
      returns that domain's top-`tool_retrieval_limit` raw tools, resolved
      back to live tools via `TOOL_REGISTRY` and bound *directly* to the
      master LLM.

Two degraded outcomes, both still returning a *usable* `ToolSelection` —
never nothing, never a broad rebind of every domain's tools:

  - No domain found (Layer 1a returns no candidates — unsynced/empty domain
    catalog, embedding/DB error, or genuinely nothing close — or Layer 1b
    rejects every candidate: null id, hallucinated id, confidence below
    `router_confidence_threshold`, or a gateway error) — bind only
    `search_documents`, with `CATEGORY_NOT_SUPPORTED_NOTICE` injected
    into the model's context so it knows why no domain tool is available.
  - Domain found but Layer 2 finds nothing (empty/unsynced tool catalog,
    embedding/DB error) — bind only `search_documents`, no notice needed
    (its presence is the signal: search the knowledge base if the domain
    tool isn't applicable, otherwise answer directly).

`search_documents` is bound on *every* call, unconditionally — it is the
core RAG capability, not something routing should gate.

Only the *infrastructure* half of those degraded outcomes (embedding/DB error,
or Layer 1b's model chain exhausted) emits the `router_degraded` Langfuse score
(`_ROUTER_DEGRADED_SCORE`) — a correct "no domain fits" verdict (null/low
-confidence/hallucinated id, or no vector candidates) does not, since that's the
router working as intended. See that constant for why the canary exists.

`select_tools`'s `raw_tool_names` is a narrow escape hatch, not an ACL: pass
explicit raw tool names to bypass routing entirely and bind exactly those
(plus search_documents) — used by the offline test suite and any caller that
wants to pin specific tools without paying for a routing round-trip. Leave
it empty (the default for every task's `RagSettings.task_tools` entry) to
always get full-catalog routing.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum

from langchain_core.tools import BaseTool

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.embeddings import embed_text
from modules.router import (
    RouterInput,
    RouterModule,
    ToolDomainChoice,
    default_router_config,
)
from observability.otel import observe, score_current_trace, span, update_current_span
from settings import get_settings as get_rag_settings
from status import StatusStage, emit_status
from task_type import TaskType
from tool_names import DomainToolName, ToolDomain
from tools import TOOL_DOMAIN_DESCRIPTIONS, TOOL_REGISTRY, resolve_tools
from storages.postgres.models import SpanKind
from storages.providers import get_tool_catalog_store, get_tool_domain_catalog_store

logger = logging.getLogger(__name__)

CATEGORY_NOT_SUPPORTED_NOTICE = (
    "Domain/category not supported for this request — no specialized tool "
    "domain matches it. Use search_documents to check the knowledge base; "
    "otherwise answer directly."
)

_ALL_DOMAIN_IDS = [g.value for g in ToolDomain]

# Deterministic canary for *silent* routing degradation. The router degrades to
# search_documents-only for two very different reasons: a correct verdict (a
# conceptual message, or a hard problem it deliberately hands to search_documents —
# null/low-confidence/hallucinated domain id, or no vector candidates) versus an
# infrastructure failure (embedding/DB error, or the Layer-1b confirmation model
# being unavailable / returning unparseable structured output through the whole
# chain). Only the latter is a problem, and today it's invisible — it shows up
# only as the *absence* of a `tool_compliance` score (which needs a confident
# domain match to fire). This score makes that failure chirp instead of going
# silent, sliced by cause so a spike points at the broken layer. Emitted only on
# the infra-failure paths, never on a correct "no domain fits" verdict.
# Best-effort + keyless-no-op, same contract as `tool_compliance`.
#
# Emitted CATEGORICAL with the cause as the score *value* (not NUMERIC-1.0 with
# the cause in a free-text comment): Langfuse's scores-numeric dashboard view
# exposes no `comment` dimension, so a comment-carried cause can't be grouped or
# alerted on — only a categorical value can be. The score fires *only* on
# degradation, so there's no "healthy" datapoint to average away; the count of
# scores is the rate, and grouping that count by value is the per-cause slice.
_ROUTER_DEGRADED_SCORE = "router_degraded"


class RouterDegradedCause(StrEnum):
    """Which layer's infrastructure failed, carried as the score's value."""

    DOMAIN_CATALOG_ERROR = "domain_catalog_error"  # Layer 1a embedding/DB error
    CONFIRM_UNAVAILABLE = "confirm_unavailable"  # Layer 1b model chain exhausted
    TOOL_CATALOG_ERROR = "tool_catalog_error"  # Layer 2 embedding/DB error


def _emit_router_degraded(cause: RouterDegradedCause) -> None:
    score_current_trace(name=_ROUTER_DEGRADED_SCORE, value=cause, data_type="CATEGORICAL")


@dataclass
class ToolSelection:
    """What `ToolRouter.select_tools` binds for one query: the tool list,
    plus an optional notice for the model when no domain tool domain covers
    the request (see the module docstring).

    `domain_matched` is True only when Layers 1+2 positively resolved a
    specific compute domain *and* bound its raw tools — i.e. the router is
    confident this query needs computation. It stays False for both degraded
    paths (search_documents-only) and for the `raw_tool_names` bypass. A caller can
    use it to force a tool call (`tool_choice="required"`) when a weak model
    would otherwise ignore the mandatory-tool instruction and answer from its
    own (unreliable) arithmetic.

    `domain` is the matched `ToolDomain` when `domain_matched` is True, else
    `None` — threaded down into each tool-call span (`RagFlow._execute_tool`)
    so a trace shows which domain Layer 1+2 resolved to, not just that some
    domain matched."""

    tools: list[BaseTool] = field(default_factory=list)
    notice: str | None = None
    domain_matched: bool = False
    domain: ToolDomain | None = None


class ToolRouter:
    """Selects the tools to bind for one query via 2-layer routing. Holds the
    gateway so its Layer-1b `RouterModule` call shares the caller's gateway
    (and thus its stubs, in tests)."""

    def __init__(self, gateway: AIGateway | None = None):
        self.gateway = gateway or get_gateway()

    @observe(name="select_tools", kind=SpanKind.ROUTING)
    async def select_tools(
        self, *, query: str, raw_tool_names: list[str] | None = None
    ) -> ToolSelection:
        search_documents = TOOL_REGISTRY[DomainToolName.SEARCH_DOCUMENTS]

        if raw_tool_names:
            # Explicit override — bypass routing entirely and bind exactly
            # these, plus search_documents. No routing work, so no status.
            return ToolSelection(tools=[*resolve_tools(raw_tool_names), search_documents])

        # Real routing work follows (embedding lookups + a RouterModule call),
        # so surface it as its own step rather than hiding under the caller's
        # "routing".
        emit_status(StatusStage.SELECTING_TOOLS)
        domain = await self._classify(query)
        if domain is None:
            return ToolSelection(tools=[search_documents], notice=CATEGORY_NOT_SUPPORTED_NOTICE)

        names = await self._retrieve(query, domain)
        tools = resolve_tools(names)
        if not tools:
            # Layer 2 couldn't narrow within the matched domain — rely on
            # search_documents rather than binding the whole domain unfiltered.
            return ToolSelection(tools=[search_documents])

        return ToolSelection(tools=[*tools, search_documents], domain_matched=True, domain=domain)

    @observe(name="tool_domain_classify", kind=SpanKind.ROUTING)
    async def _classify(self, query: str) -> ToolDomain | None:
        candidates = await self._retrieve_domain_candidates(query)
        if not candidates:
            return None

        settings = get_rag_settings()
        model_chain = settings.model_chain_for(TaskType.ROUTER, input_chars=len(query))
        module = RouterModule(default_router_config(model_chain), gateway=self.gateway)
        try:
            with span("tool_domain_confirm", kind=SpanKind.ROUTING):
                output = await module.run(
                    RouterInput(
                        query=query,
                        domains=[
                            ToolDomainChoice(
                                domain_id=g.value, description=TOOL_DOMAIN_DESCRIPTIONS[g]
                            )
                            for g in candidates
                        ],
                    )
                )
        except GatewayError as exc:
            logger.warning("tool router: confirmation unavailable, domain not found: %s", exc)
            _emit_router_degraded(RouterDegradedCause.CONFIRM_UNAVAILABLE)
            return None
        update_current_span(
            metadata={"router_domain_id": output.domain_id, "router_confidence": output.confidence}
        )
        if not output.domain_id:
            return None
        if output.confidence < settings.router_confidence_threshold:
            logger.debug(
                "tool router: low confidence %.2f < %.2f for domain %r; domain not found",
                output.confidence,
                settings.router_confidence_threshold,
                output.domain_id,
            )
            return None
        # Validate the returned id against the candidates actually offered —
        # a model may hallucinate an id outside that set.
        return {g.value: g for g in candidates}.get(output.domain_id)

    @observe(name="tool_domain_retrieval", kind=SpanKind.AI_TOOL_DOMAIN_EXEMPLARS)
    async def _retrieve_domain_candidates(self, query: str) -> list[ToolDomain]:
        settings = get_rag_settings()
        try:
            # Split so the trace separates "the embedding model was slow" from
            # "the catalog vector search was slow" — the two failure modes have
            # nothing in common but were previously one opaque span.
            with span("tool_domain_embed", kind=SpanKind.EMBEDDING):
                embedding = await embed_text(query)
            with span("tool_domain_catalog_search", kind=SpanKind.AI_TOOL_DOMAIN_EXEMPLARS):
                async with get_tool_domain_catalog_store() as store:
                    names = await store.retrieve(
                        allowed_domain_ids=_ALL_DOMAIN_IDS,
                        embedding=embedding,
                        limit=settings.domain_retrieval_limit,
                    )
        except Exception as exc:  # noqa: BLE001 — best-effort; degrade to "not found"
            logger.warning("tool router: domain catalog retrieval failed: %s", exc)
            _emit_router_degraded(RouterDegradedCause.DOMAIN_CATALOG_ERROR)
            return []
        by_value = {g.value: g for g in ToolDomain}
        candidates = [by_value[name] for name in names if name in by_value]
        # The raw Layer 1a vector-search result, before Layer 1b confirms
        # (or rejects) one of these — without this, only the final pick was
        # ever visible in a trace, never what the embedding search actually
        # surfaced as candidates.
        update_current_span(metadata={"domain_candidates": [c.value for c in candidates]})
        return candidates

    @observe(name="tool_exemplar_retrieval", kind=SpanKind.AI_TOOL_EXEMPLARS)
    async def _retrieve(self, query: str, domain: ToolDomain) -> list[str]:
        settings = get_rag_settings()
        try:
            with span("tool_exemplar_embed", kind=SpanKind.EMBEDDING):
                embedding = await embed_text(query)
            with span("tool_exemplar_catalog_search", kind=SpanKind.AI_TOOL_EXEMPLARS):
                async with get_tool_catalog_store() as store:
                    names = await store.retrieve(
                        domain_id=domain.value,
                        embedding=embedding,
                        limit=settings.tool_retrieval_limit,
                    )
        except Exception as exc:  # noqa: BLE001 — best-effort; degrade to caller fallback
            logger.warning("tool router: catalog retrieval failed, falling back: %s", exc)
            _emit_router_degraded(RouterDegradedCause.TOOL_CATALOG_ERROR)
            return []
        # Layer 2's raw vector-search result within the matched domain,
        # before `TOOL_REGISTRY` resolves names back to live tools — same
        # "show the candidates, not just the pick" gap as Layer 1a.
        update_current_span(metadata={"tool_candidates": names})
        return names
