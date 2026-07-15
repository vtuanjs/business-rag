"""Hint generation module: produces progressive hints without revealing the answer."""

from pydantic import BaseModel, Field, field_validator

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt

DEFAULT_HINT_PROMPT = load_prompt("hint").prompt


class HintInput(BaseModel):
    question: str
    student_attempt: str | None = None
    # Human-readable grade/school line (see
    # agents.context.TutorContext.student_level_description) — told to the
    # model explicitly so it picks a grade-appropriate method itself,
    # rather than relying solely on which few-shot example happened to
    # rank first. `None` when the caller didn't set a grade/school.
    student_level: str | None = None
    # A `data:` URI for an image of the question, if the student attached one.
    image_url: str | None = None
    # Exact tool results gathered ahead of this call (see
    # TutorFlow._gather_tool_context) — e.g. a computed value from
    # math_tools_agent — so the hint can build on a verified number instead
    # of the model doing the arithmetic itself.
    tool_context: str | None = None
    # Nearest-matching worked example(s) from the few-shot example bank
    # (see examples.retriever.format_examples) — the sole source of
    # examples in the prompt (DEFAULT_HINT_PROMPT carries none of its own),
    # so a retrieval miss (bank unsynced, embedding model down, no close
    # match) means this call runs with no example at all, not a fallback one.
    few_shot_examples: str | None = None


_HINT_TEXT_KEYS = ("text", "hint", "content", "value")


class HintOutput(BaseModel):
    hints: list[str] = Field(min_length=1, max_length=3)

    @field_validator("hints", mode="before")
    @classmethod
    def _unwrap_hint_objects(cls, value: object) -> object:
        # Ollama's function-calling structured-output method (forced for
        # Ollama models — see client_factory.structured_output_method) has
        # been observed wrapping each list[str] item in an object instead of
        # emitting a bare string: either a single-key wrapper, e.g.
        # {"hint": "..."}, or a richer multi-key shape carrying a known
        # text-bearing key alongside others, e.g.
        # {"display_math": True, "text": "..."}. Unwrap either shape here
        # rather than failing validation on an otherwise-correct response.
        if not isinstance(value, list):
            return value
        return [cls._unwrap_hint_item(item) for item in value]

    @staticmethod
    def _unwrap_hint_item(item: object) -> object:
        if not isinstance(item, dict):
            return item
        if len(item) == 1:
            return next(iter(item.values()))
        for key in _HINT_TEXT_KEYS:
            if key in item and isinstance(item[key], str):
                return item[key]
        return item


class HintModule(BaseModule[HintInput, HintOutput]):
    output_schema = HintOutput

    def render_input(self, data: HintInput) -> str | list[dict]:
        parts = [f"Question:\n{data.question}"]
        if data.student_level:
            parts.append(
                f"Student level: {data.student_level}. Use only methods appropriate for "
                "this level (e.g. don't reach for a technique not yet taught at this grade)."
            )
        if data.student_attempt:
            parts.append(f"Student's attempt so far:\n{data.student_attempt}")
        if data.tool_context:
            parts.append(
                f"Verified tool results (rely on these, don't recompute):\n{data.tool_context}"
            )
        if data.few_shot_examples:
            parts.append(data.few_shot_examples)
        text = "\n\n".join(parts)
        if not data.image_url:
            return text
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


def default_hint_config() -> ModuleConfig:
    return ModuleConfig(system_prompt=DEFAULT_HINT_PROMPT, temperature=0.3)
