"""Conversation memory management (ai.md §6: short-term vs long-term memory,
summarization).

Rolling summary: once a chat thread's unfolded tail exceeds
`recent_history_token_budget` estimated tokens (the primary, content-driven
trigger — not a fixed turn count) or, as a fallback, `keep_recent_turns`
messages, everything except the newest message is folded into a running
summary via a single `SummaryModule` call (LIGHT-tier, see `TaskType.MEMORY`),
so long tutoring threads stop growing the prompt linearly. Folding this way —
in one batch down to the newest message, not by shrinking just enough to
squeeze under the cap — is what keeps cadence batchy (roughly every N tokens
of new content, not every single turn past the threshold): the unfolded tail
resets to size 1 after a fold and has to regrow past the threshold before the
next one fires. See `condense_history`. `TutorFlow.chat_reply` calls this
before building the prompt and persists the returned summary on
`TutorState.chat_summary` via the checkpointer.

Long-term memory (a per-student profile stored outside the thread) is a
separate, later concern — not implemented here.
"""

from typing import Any

from langchain_core.messages import BaseMessage

from ai_gateway import AIGateway
from ai_gateway.models import estimate_tokens
from modules.base import ModuleConfig
from modules.summary import DEFAULT_SUMMARY_PROMPT, SummaryInput, SummaryModule
from observability.otel import observe, update_current_span
from settings import get_settings as get_tutor_settings
from status import StatusStage, emit_status
from storages.postgres.models import SpanKind


def _format_message(message: Any) -> str:
    role = type(message).__name__.removesuffix("Message") or "Message"
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = str(content)
    return f"{role}: {content}"


def _estimate_message_tokens(messages: list[Any]) -> int:
    return estimate_tokens(sum(len(_format_message(m)) for m in messages))


@observe(name="condense_history", kind=SpanKind.SUMMARY)
async def condense_history(
    messages: list[Any],
    *,
    keep_recent_turns: int | None = None,
    recent_history_token_budget: int | None = None,
    existing_summary: str | None = None,
    gateway: AIGateway | None = None,
    model_chain: list[str] | None = None,
    temperature: float = 0.0,
    system_prompt: str = DEFAULT_SUMMARY_PROMPT,
    max_tokens: int | None = None,
    config: dict | None = None,
) -> tuple[str | None, list[BaseMessage]]:
    """Return (rolling summary, recent messages to keep verbatim).

    `recent_history_token_budget` (estimated tokens) is the primary, dynamic
    trigger: whenever `messages`' estimated size exceeds it, a fold happens.
    This is what makes fold cadence content-driven instead of a fixed turn
    count — a handful of long pasted problems folds in 2 turns, a run of
    short chat lines can stay verbatim for many more.

    `keep_recent_turns` is a secondary, fallback trigger on message *count* —
    not the primary one — guarding against unbounded growth on threads whose
    messages are individually small enough to never trip the token budget.
    `0` disables it (token budget alone governs).

    A single message is never folded away, whatever its size — there'd be
    nothing left to fold a partial version into — so below 2 messages this is
    always a passthrough. Otherwise, once either trigger fires, everything
    except the newest message (this turn's own question, still needing an
    answer) is folded in one `SummaryModule` call — not just enough to squeeze
    back under the cap. That's what keeps this batchy rather than refolding
    on every turn past the threshold: the unfolded tail resets to size 1 and
    has to regrow past the threshold before the next fold fires. `None` (the
    default for both caps) resolves to the matching `TutorSettings` field.
    """
    if keep_recent_turns is None:
        keep_recent_turns = get_tutor_settings().keep_recent_turns
    if recent_history_token_budget is None:
        recent_history_token_budget = get_tutor_settings().recent_history_token_budget

    over_turn_ceiling = keep_recent_turns > 0 and len(messages) > keep_recent_turns
    over_token_budget = _estimate_message_tokens(messages) > recent_history_token_budget

    if len(messages) <= 1 or not (over_turn_ceiling or over_token_budget):
        update_current_span(
            metadata={"memory_folded": False, "memory_unfolded_count": len(messages)}
        )
        return existing_summary, list(messages)

    to_condense, recent = messages[:-1], messages[-1:]

    # A real (LIGHT-tier) LLM call folds the older turns into the summary —
    # the slowest hidden step on a long thread, so give the UI its own signal
    # rather than letting it hide under "routing".
    fold_reason = "token_budget" if over_token_budget else "turn_ceiling"
    update_current_span(
        metadata={
            "memory_folded": True,
            "memory_fold_reason": fold_reason,
            "memory_condensed_count": len(to_condense),
            "memory_unfolded_count": len(recent),
        }
    )
    emit_status(StatusStage.SUMMARIZING)
    module = SummaryModule(
        ModuleConfig(
            model_chain=model_chain,
            temperature=temperature,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        ),
        gateway=gateway,
    )
    result = await module.run(
        SummaryInput(
            existing_summary=existing_summary,
            transcript="\n".join(_format_message(m) for m in to_condense),
        ),
        config=config,
    )
    return result.summary, list(recent)
