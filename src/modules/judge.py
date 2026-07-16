"""LLM-as-judge module: scores ONE eval criterion on one system output.

A judge is a normal `BaseModule`, so it gets gateway fallback and circuit
breaking for free. The design engineers around the known judge biases
(ai.md §5): one narrow criterion per call with an explicit rubric (no
clustered 1-10 scales over "quality"), reasoning required before the
verdict, and a boolean verdict rather than a score the model can hedge.
Self-preference bias is config's job — point the JUDGE task's model chain
at a different family than the one under evaluation
(TASK_MODEL_CHAINS='{"judge": [...]}').
"""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt
from settings import get_settings
from task_type import TaskType

DEFAULT_JUDGE_PROMPT = load_prompt("judge").prompt


class JudgeInput(BaseModel):
    question: str
    student_attempt: str | None = None
    output: str
    criterion: str
    rubric: str


class JudgeOutput(BaseModel):
    # Reasoning comes first so verdict tokens are conditioned on it.
    reasoning: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0, description="Degree the criterion is met, 0-1")


class JudgeModule(BaseModule[JudgeInput, JudgeOutput]):
    output_schema = JudgeOutput

    def render_input(self, data: JudgeInput) -> str:
        parts = [f"Task given to the system:\n{data.question}"]
        if data.student_attempt:
            parts.append(f"Student's attempt included with the task:\n{data.student_attempt}")
        parts.append(f"System output under evaluation:\n{data.output}")
        parts.append(f"Criterion: {data.criterion}\nRubric: {data.rubric}")
        return "\n\n".join(parts)


def default_judge_config() -> ModuleConfig:
    return ModuleConfig(
        system_prompt=DEFAULT_JUDGE_PROMPT,
        temperature=0.0,
        max_tokens=get_settings().task_max_tokens.get(TaskType.JUDGE),
    )
