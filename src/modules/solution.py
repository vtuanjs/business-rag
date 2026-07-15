"""Solution generation module: full worked solution with steps and final answer."""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt

DEFAULT_SOLUTION_PROMPT = load_prompt("solution").prompt


class SolutionInput(BaseModel):
    question: str
    # Human-readable grade/school line (see
    # agents.context.TutorContext.student_level_description) — told to the
    # model explicitly so it picks a grade-appropriate method itself,
    # rather than relying solely on which few-shot example happened to
    # rank first. `None` when the caller didn't set a grade/school.
    student_level: str | None = None
    # A `data:` URI for an image of the question, if one was attached.
    image_url: str | None = None
    # Exact tool results gathered ahead of this call (see
    # TutorFlow._gather_tool_context) — e.g. a computed value from
    # physics_tools_agent — so the worked solution can build on a verified
    # number instead of the model doing the arithmetic itself.
    tool_context: str | None = None
    # Nearest-matching worked example(s) from the few-shot example bank
    # (see examples.retriever.format_examples) — the sole source of
    # examples in the prompt (DEFAULT_SOLUTION_PROMPT carries none of its
    # own), so a retrieval miss (bank unsynced, embedding model down, no
    # close match) means this call runs with no example at all.
    few_shot_examples: str | None = None


class SolutionOutput(BaseModel):
    overview: str = Field(description="One-paragraph approach summary")
    steps: list[str] = Field(description="Ordered worked-solution steps")
    final_answer: str = Field(
        description="The final answer, with any math wrapped in LaTeX delimiters"
    )


class SolutionModule(BaseModule[SolutionInput, SolutionOutput]):
    output_schema = SolutionOutput

    def render_input(self, data: SolutionInput) -> str | list[dict]:
        text = f"Question:\n{data.question}"
        if data.student_level:
            text += (
                f"\n\nStudent level: {data.student_level}. Use only methods appropriate for "
                "this level (e.g. don't reach for a technique not yet taught at this grade)."
            )
        if data.tool_context:
            text += (
                f"\n\nVerified tool results (rely on these, don't recompute):\n{data.tool_context}"
            )
        if data.few_shot_examples:
            text += f"\n\n{data.few_shot_examples}"
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_solution_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_SOLUTION_PROMPT, temperature=0.0)
