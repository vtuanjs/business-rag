"""Answer-completeness gate for the tool loop's per-round agent loop
(`agents.flows.rag_flow.RagFlow.chat_reply`).

Once the router (`tools.router.ToolRouter`, re-run every round — see
`modules.router`) stops binding a fresh domain and the model produces a
reply with no tool calls, that reply *looks* final but might not be: a query
needing two domains' tools (a data lookup, then a calculation on it) can
stop after the first if the model, holding a real answer for half the
request, doesn't think to keep going. This module gives that draft one
cheap judgment pass — does it actually satisfy the user's request given
what's run so far, or is the loop stopping a round early — before
`chat_reply` commits to it and returns.

A normal `BaseModule` (schema-validated output, gateway fallback/circuit
breaking like every other call); routed through `TaskType.VERIFY_ANSWER`
(LIGHT tier) by its caller."""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt
from settings import get_settings
from task_type import TaskType

DEFAULT_VERIFY_ANSWER_PROMPT = load_prompt("verify_answer").prompt


class VerifyAnswerInput(BaseModel):
    query: str
    # This turn's tool results so far, rendered the same way as
    # `modules.router.RouterInput.context` — `None` when no tool has run yet
    # (a round-0 draft that skipped a domain-matched forced tool call).
    context: str | None = None
    draft_answer: str


class VerifyAnswerOutput(BaseModel):
    # Reasoning first so the verdict is conditioned on it, not the other way
    # round (same idiom as RouterOutput/JudgeModule).
    reasoning: str
    complete: bool = Field(
        description="True if the draft answer fully addresses the user's request given what "
        "has already run this turn; False if something the request asked for is still "
        "missing and another tool call could supply it."
    )


class VerifyAnswerModule(BaseModule[VerifyAnswerInput, VerifyAnswerOutput]):
    output_schema = VerifyAnswerOutput

    def render_input(self, data: VerifyAnswerInput) -> str:
        parts = [f"User request:\n{data.query}"]
        if data.context:
            parts.append(data.context)
        parts.append(f"Draft answer:\n{data.draft_answer}")
        return "\n\n".join(parts)


def default_verify_answer_config(model_chain: list[str] | None) -> ModuleConfig:
    return ModuleConfig(
        model_chain=model_chain,
        system_prompt=DEFAULT_VERIFY_ANSWER_PROMPT,
        temperature=0.0,
        max_tokens=get_settings().task_max_tokens.get(TaskType.VERIFY_ANSWER),
    )
