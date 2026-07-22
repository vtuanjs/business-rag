"""Layer-1b intent-confirmation module for the 2-layer tool router.

`tools.router.ToolRouter` narrows a query to a handful of candidate
`ToolDomain`s by embedding search (Layer 1a, over `storages.postgres.
AiToolDomain`) before calling this module to confirm — or reject — one of
those candidates, rather than classifying from the full taxonomy of every
domain a task is allowed to use. Given a user request and that narrowed
candidate list, it returns the single domain the request most likely needs —
or `None` when no candidate clearly applies. A normal `BaseModule` (its
reply is schema-validated by the gateway, not free text), so it gets gateway
fallback/circuit-breaking like every other LLM call; routed through
`TaskType.ROUTER` (LIGHT tier) by its caller.

Reasoning-before-verdict (same idiom as `JudgeModule`) so the domain choice is
conditioned on a brief rationale rather than guessed; `domain_id` is a bare
string (not an enum) because the *candidate* set varies per call — the
caller validates the returned id against the candidates it offered and
treats anything unrecognized, or `None`, as "domain not found".

`agents.flows.rag_flow.RagFlow` calls this module fresh at the top of every
tool-loop round, not just once per turn — `RouterInput.context` carries what
earlier rounds' tools already returned, so a query needing two domains (e.g.
a data lookup then a calculation on it) gets a different domain confirmed
each round instead of being stuck with round 0's pick for the whole turn.

`RouterInput.draft_answer` is the other half of that: when a round produces
a reply with no further tool calls, `tools.router.ToolRouter.
verify_and_route` passes that reply here and asks this SAME call to also
judge whether it fully satisfies the request (`RouterOutput.complete`) —
merging what would otherwise be two sequential LLM round-trips (a
standalone completeness check, then a fresh classify for the next round)
into one. `None` for a plain classify call with nothing yet to judge."""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt
from settings import get_settings
from task_type import TaskType

DEFAULT_ROUTER_PROMPT = load_prompt("router").prompt


class ToolDomainChoice(BaseModel):
    """One selectable domain in the router's taxonomy."""

    domain_id: str
    description: str


class RouterInput(BaseModel):
    query: str
    domains: list[ToolDomainChoice]
    # Tool results already produced earlier this turn (rag_flow re-routes
    # once per tool-loop round, not just at round 0) — lets the router
    # confirm a *different* domain once the first one's tool has run,
    # instead of being stuck with whatever it picked before any tool
    # executed. `None` on round 0, when nothing has run yet.
    context: str | None = None
    # A tool-call-free reply already produced this round, awaiting a
    # completeness verdict — set only by `ToolRouter.verify_and_route`. When
    # present, this call does double duty: confirm/reject `RouterOutput.
    # complete`, AND (if rejected) pick the next domain in the same
    # response. `None` for an ordinary classify call.
    draft_answer: str | None = None


class RouterOutput(BaseModel):
    # Reasoning first so the id is conditioned on it, not the other way round.
    reasoning: str
    domain_id: str | None = Field(
        default=None, description="The chosen domain's id, or null if none clearly applies."
    )
    # Defaults to fully-confident so a model/schema that omits it (or a test
    # constructing the output by hand) behaves as a normal confident route;
    # the router only *falls back* on an explicit low score.
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="0-1 confidence that the chosen domain's routine tools can handle the "
        "request; low for hard/unusual/multi-domain problems.",
    )
    # Only meaningful when `RouterInput.draft_answer` was set — whether that
    # draft fully satisfies the request. Defaults True so an ordinary
    # classify call (nothing to judge) doesn't have to think about this
    # field at all; `ToolRouter.verify_and_route` is the only caller that
    # reads it.
    complete: bool = Field(
        default=True,
        description="Only relevant when a draft answer was given: True if it fully addresses "
        "the request already covered, False if something the request asked for is still "
        "missing and another tool call could supply it.",
    )


class RouterModule(BaseModule[RouterInput, RouterOutput]):
    output_schema = RouterOutput

    def render_input(self, data: RouterInput) -> str:
        lines = [f"- {choice.domain_id}: {choice.description}" for choice in data.domains]
        taxonomy = "\n".join(lines)
        parts = [f"Tool domains:\n{taxonomy}", f"User message:\n{data.query}"]
        if data.context:
            parts.append(data.context)
        if data.draft_answer:
            parts.append(
                f"Draft answer already produced (no further tool calls yet):\n{data.draft_answer}"
            )
        return "\n\n".join(parts)


def default_router_config(model_chain: list[str] | None) -> ModuleConfig:
    return ModuleConfig(
        model_chain=model_chain,
        system_prompt=DEFAULT_ROUTER_PROMPT,
        temperature=0.0,
        max_tokens=get_settings().task_max_tokens.get(TaskType.ROUTER),
    )
