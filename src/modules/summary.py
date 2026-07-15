"""Rolling-summary module: compresses older chat turns into a running
summary (ai.md §3/§6: context window management, short-term memory
summarization) so long tutoring threads stop growing the prompt linearly.
Called from `agents.memory.condense_history`.
"""

from pydantic import BaseModel

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt

DEFAULT_SUMMARY_PROMPT = load_prompt("summary").prompt


class SummaryInput(BaseModel):
    existing_summary: str | None = None
    transcript: str


class SummaryOutput(BaseModel):
    summary: str


class SummaryModule(BaseModule[SummaryInput, SummaryOutput]):
    output_schema = SummaryOutput

    def render_input(self, data: SummaryInput) -> str:
        parts = []
        if data.existing_summary:
            parts.append(f"Previous summary:\n{data.existing_summary}")
        parts.append(f"Next chunk of transcript to fold in:\n{data.transcript}")
        return "\n\n".join(parts)


def default_summary_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_SUMMARY_PROMPT, temperature=0.0)
