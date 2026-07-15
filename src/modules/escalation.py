"""Escalation module: a stronger-model, step-by-step answer for a
computational question none of the domain tool domains could handle. Called
from `tools.escalation.agent.EscalationAgent`, not from a graph
node — this task has no user-facing routing command of its own, unlike
chat/hint/solution."""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt

DEFAULT_ESCALATION_PROMPT = load_prompt("escalation").prompt


class EscalationInput(BaseModel):
    question: str


class EscalationOutput(BaseModel):
    steps: list[str] = Field(description="Ordered, self-contained reasoning steps")
    final_answer: str = Field(
        description="The final answer, with any math wrapped in LaTeX delimiters"
    )


class EscalationModule(BaseModule[EscalationInput, EscalationOutput]):
    output_schema = EscalationOutput

    def render_input(self, data: EscalationInput) -> str | list[dict]:
        return f"Question:\n{data.question}"


def default_escalation_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_ESCALATION_PROMPT, temperature=0.0, thinking=True)
