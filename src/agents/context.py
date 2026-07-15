"""Runtime-injectable configuration for the tutor graph.

Everything here is tunable per-assistant without redeploying code: which
model chain each capability uses, temperatures, and the system prompts
themselves. Prompt fields carry `langgraph_type: "prompt"` metadata so
LangGraph Studio/Platform renders them as editable prompt fields.
"""

from pydantic import BaseModel, Field

from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from examples.school import SCHOOL_LEVEL_LABELS, SchoolLevel
from modules.hint import DEFAULT_HINT_PROMPT
from modules.solution import DEFAULT_SOLUTION_PROMPT
from modules.summary import DEFAULT_SUMMARY_PROMPT
from prompts.loader import load_prompt

DEFAULT_CHAT_PROMPT = load_prompt("chat").prompt


def _prompt_field(default: str, description: str) -> str:
    return Field(  # type: ignore[return-value]
        default=default,
        description=description,
        json_schema_extra={"langgraph_type": "prompt"},
    )


class TutorContext(BaseModel):
    # Model chains: first entry primary, rest fallbacks. None -> gateway default.
    chat_model_chain: list[str] | None = None
    hint_model_chain: list[str] | None = None
    solution_model_chain: list[str] | None = None
    # Rolling-summary memory (agents.memory.condense_history).
    memory_model_chain: list[str] | None = None

    # An explicit *raw* tool-name override (by tools.TOOL_REGISTRY
    # name) — a narrow escape hatch from routing, not a domain allowlist.
    # tools.router.ToolRouter always runs full 2-layer routing
    # across every synced domain unless this is non-empty, in which case
    # routing is bypassed and exactly these names are bound instead (plus
    # escalation_tools_agent, which is unconditional either way). Leave
    # empty (the default) for full-catalog routing. Hint/solution never run
    # chat's full Reason->Act->Observe loop over conversation history — see
    # TutorFlow._gather_tool_context — but can still call tools once ahead
    # of their single structured-output call, so a hint or worked solution
    # can rely on an exact computed value instead of the model's own
    # arithmetic.
    chat_tool_names: list[str] = Field(default_factory=list)
    hint_tool_names: list[str] = Field(default_factory=list)
    solution_tool_names: list[str] = Field(default_factory=list)

    # Guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run on
    # user-supplied input before the model is called. Empty -> no checks.
    chat_guardrail_names: list[str] = Field(default_factory=list)
    hint_guardrail_names: list[str] = Field(default_factory=list)
    solution_guardrail_names: list[str] = Field(default_factory=list)

    # A LangChain image content block (see ai_gateway.multimodal.
    # image_content_block) for an image attached to the newest chat turn.
    # Set per-invocation by api/app.py, which is the only layer allowed to
    # touch storages.ObjectStore — never persisted, since context (unlike
    # state.messages) isn't checkpointed. TutorFlow.chat_reply attaches it
    # to the newest message for the gateway call only.
    chat_image_block: dict | None = None

    # Student grade/school-level, set per-invocation from the request body
    # (api/service.py) — same "never persisted" rule as chat_image_block.
    # Threaded into ExampleRetriever.retrieve (TutorFlow.generate_hints/
    # generate_solution/chat_reply) so few-shot grounding can prefer an
    # example authored for this grade over one for a lower or unspecified
    # grade (examples.grades.GRADES), and can filter to this school level.
    # `None` (the default) leaves both dimensions unscoped, same as today.
    grade: str | None = None
    school: SchoolLevel | None = None

    def student_level_description(self) -> str | None:
        """Human-readable line for the model's prompt (e.g. "Grade 8
        (Middle School)") — told explicitly, not left for the model to
        infer solely from which few-shot example happened to rank first.
        `None` when neither `grade` nor `school` is set."""
        if self.grade is None and self.school is None:
            return None
        parts = []
        if self.grade is not None:
            parts.append(f"Grade {self.grade}")
        if self.school is not None:
            label = SCHOOL_LEVEL_LABELS[self.school]
            parts.append(f"({label})" if parts else label)
        return " ".join(parts)

    chat_temperature: float = 0.5
    hint_temperature: float = 0.3
    solution_temperature: float = 0.0
    memory_temperature: float = 0.0

    # Output-length caps, per task. None -> provider default (uncapped).
    # Tuned 2026-07-12 from real `just eval` runs against the live cloud-first
    # chain (see docs/checklist.json "token budgeting"): observed real output
    # was ~20-200 tokens per task in the common case, with occasional
    # reasoning-heavy models (e.g. cerebras:gpt-oss-120b) producing up to
    # ~1300 output tokens on a chat turn. Each cap below is set well above
    # the observed max for headroom on a harder question, not tight to the
    # median, since truncating a real answer is worse than an occasionally
    # generous cap.
    chat_max_tokens: int | None = 2048
    hint_max_tokens: int | None = 768
    # solution_thinking defaults to True with a 2048-token thinking budget
    # (below) — Anthropic requires max_tokens > thinking.budget_tokens, so
    # this must clear that plus real room for the structured solution output
    # itself (observed ~130-180 tokens), not just the output alone.
    solution_max_tokens: int | None = 4096
    memory_max_tokens: int | None = 1024

    # Extended/deliberate reasoning (ai_gateway.thinking) — worked solutions
    # benefit from deliberate multi-step reasoning; a no-op on models with no
    # known thinking mode, so on-by-default here is safe. Not enabled for
    # chat/hint: chat is latency-sensitive and tool-driven, hints are meant
    # to be quick nudges, not deep derivations.
    solution_thinking: bool = True
    solution_thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS

    chat_system_prompt: str = _prompt_field(DEFAULT_CHAT_PROMPT, "Free-form tutoring chat")
    hint_system_prompt: str = _prompt_field(DEFAULT_HINT_PROMPT, "Progressive hint generation")
    solution_system_prompt: str = _prompt_field(DEFAULT_SOLUTION_PROMPT, "Worked solution")
    memory_system_prompt: str = _prompt_field(
        DEFAULT_SUMMARY_PROMPT, "Rolling chat-history summary for long threads"
    )
