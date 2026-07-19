"""Conversation memory management: short-term (verbatim recent turns) vs.
long-term (rolling summary).

Rolling summary: once a chat thread's unfolded tail exceeds
`recent_history_token_budget` estimated tokens (the primary, content-driven
trigger — not a fixed turn count) or, as a fallback, `keep_recent_turns`
messages, everything except the newest message is folded into a running
summary via a single `SummaryModule` call (LIGHT-tier, see `TaskType.MEMORY`),
so long chat threads stop growing the prompt linearly. Both triggers count
only the *visible conversation* — user turns and assistant replies — never the
tool-call requests or retrieval-payload `ToolMessage`s that also live in
history (see `_is_conversation_message`); a turn's retrieved chunks are
internal machinery, so the budget measures actual dialogue size and folds on
the same content the UI's context ring shows. Folding this way — in
one batch down to the newest message, not by shrinking just enough to
squeeze under the cap — is what keeps cadence batchy (roughly every N tokens
of new content, not every single turn past the threshold): the unfolded tail
resets to size 1 after a fold and has to regrow past the threshold before the
next one fires. See `condense_history`. `RagFlow.chat_reply` calls this
before building the prompt and persists the returned summary on
`RagState.chat_summary` via the checkpointer.
"""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ai_gateway import AIGateway
from ai_gateway.models import estimate_tokens
from modules.base import ModuleConfig
from modules.summary import DEFAULT_SUMMARY_PROMPT, SummaryInput, SummaryModule
from observability.otel import observe, update_current_span
from settings import get_settings
from status import StatusStage, emit_status
from storages.postgres.models import SpanKind


def _format_message(message: Any) -> str:
    role = type(message).__name__.removesuffix("Message") or "Message"
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = str(content)
    return f"{role}: {content}"


def _is_conversation_message(message: Any) -> bool:
    """Only the visible conversation — a user's input and the assistant's
    reply to them — counts toward the rolling-memory budget/ceiling and gets
    folded into the summary. `ToolMessage` retrieval payloads (a
    `search_documents` result is the top reranked chunks + context headers,
    often several thousand tokens) and the tool-call `AIMessage`s that request
    them are internal turn machinery: invisible to the user, re-fetched every
    turn, and never part of "the conversation so far." Counting them would
    fire the fold on hidden retrieval bulk instead of on actual dialogue size
    — and it's the same content `RagFlow._finalize_usage` already excludes
    from the context-ring token count, so the two counters would otherwise
    disagree (fold at ~8k of Human+AI+chunks while the UI shows ~3k of
    Human+AI)."""
    return isinstance(message, (HumanMessage, AIMessage)) and not getattr(
        message, "tool_calls", None
    )


def _estimate_message_tokens(messages: list[Any]) -> int:
    return estimate_tokens(sum(len(_format_message(m)) for m in messages))


# Stamped onto a turn's `HumanMessage.additional_kwargs` at build time
# (`api.service.build_chat_state_and_context`) with the originating Hatchet
# `workflow_run_id`. A replay re-runs the *same* run, so the replayed human
# message carries the *same* key as the original — which is how
# `dedupe_replayed_turns` tells a replay apart from a user who merely typed
# the same text again (a distinct run, hence a distinct key). Not the message
# `id`: that would make LangGraph's `add_messages` collapse the duplicate at
# write time, and the point is to keep it stored (useful when testing a
# replay) while hiding it from the prompt/UI.
REPLAY_KEY = "replay_run_id"


def _replay_key(message: BaseMessage) -> str | None:
    return (getattr(message, "additional_kwargs", None) or {}).get(REPLAY_KEY)


def dedupe_replayed_turns(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Collapse an adjacent replayed turn, keeping the last copy.

    A Hatchet Replay (ADR 0020) re-runs a finished chat turn: it appends a
    *second* `HumanMessage` (with a fresh id, so `add_messages` doesn't
    collapse it) plus a fresh reply rather than overwriting the first. The
    duplicate is left in the checkpointer on purpose — useful when testing a
    replay — but feeding the model the same turn twice wastes context and can
    confuse it, so this drops it for the *prompt/UI only*.

    A "turn" is a `HumanMessage` plus every following message up to the next
    `HumanMessage` (its reply and any tool-call/`ToolMessage` machinery). Two
    turns collapse only when their human messages carry the **same
    `REPLAY_KEY`** (the originating run id) **and** are adjacent — the exact
    replay shape. Keying on the run id, not the text, is what makes this safe:
    a user who legitimately re-asks the same question is a *different* run, so
    its key differs and both turns are kept. A human message with no key (a
    pre-feature message, or a non-task path that never stamped one) never
    collapses. Being a pure function of an append-only log, the collapsed
    prefix is stable across turns, so `condensed_message_count` stays aligned.
    """
    turns: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, HumanMessage) or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)

    kept: list[list[BaseMessage]] = []
    for turn in turns:
        head = turn[0]
        if (
            isinstance(head, HumanMessage)
            and kept
            and isinstance(kept[-1][0], HumanMessage)
            and (key := _replay_key(head)) is not None
            and key == _replay_key(kept[-1][0])
        ):
            kept[-1] = turn  # keep the last (most recent) copy
        else:
            kept.append(turn)
    return [message for turn in kept for message in turn]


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
    trigger: whenever the *visible conversation* in `messages` (user turns +
    assistant replies, per `_is_conversation_message` — tool-call/retrieval
    messages don't count) exceeds it, a fold happens. This is what makes fold
    cadence content-driven instead of a fixed turn count — a handful of long
    pasted passages folds in 2 turns, a run of short chat lines can stay
    verbatim for many more.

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
    default for both caps) resolves to the matching `RagSettings` field.
    """
    if keep_recent_turns is None:
        keep_recent_turns = get_settings().keep_recent_turns
    if recent_history_token_budget is None:
        recent_history_token_budget = get_settings().recent_history_token_budget

    # Both triggers measure only the visible conversation (see
    # `_is_conversation_message`) — never the tool-call/retrieval-payload
    # messages that bloat history but aren't dialogue. The fold itself still
    # slices the full `messages` array below, so nothing is lost from history
    # and the cursor math stays correct; only the *decision to fold* and the
    # *summarized transcript* ignore the machinery.
    conversation = [m for m in messages if _is_conversation_message(m)]
    over_turn_ceiling = keep_recent_turns > 0 and len(conversation) > keep_recent_turns
    over_token_budget = _estimate_message_tokens(conversation) > recent_history_token_budget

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
            transcript="\n".join(
                _format_message(m) for m in to_condense if _is_conversation_message(m)
            ),
        ),
        config=config,
    )
    return result.summary, list(recent)


@observe(name="summarize_for_handoff", kind=SpanKind.SUMMARY)
async def summarize_for_handoff(
    messages: list[Any],
    *,
    existing_summary: str | None = None,
    gateway: AIGateway | None = None,
    model_chain: list[str] | None = None,
    temperature: float = 0.0,
    system_prompt: str = DEFAULT_SUMMARY_PROMPT,
    max_tokens: int | None = None,
    config: dict | None = None,
) -> str | None:
    """Fold an entire thread into one carry-over summary, for seeding a new
    chat when a thread hits its hard length cap (`Settings.max_thread_tokens`).

    Unlike `condense_history`, nothing is kept verbatim — the thread is over,
    so there is no "recent tail" to preserve: every user/assistant turn (plus
    any prior rolling summary already folded mid-thread) is compressed into a
    single handoff summary the next chat can start from. Tool machinery is
    excluded (`_is_conversation_message`), same as the rolling fold. Returns
    `existing_summary` unchanged when there is no conversation to fold — a
    thread with nothing but the prior summary has nothing new to add."""
    conversation = [m for m in messages if _is_conversation_message(m)]
    if not conversation:
        return existing_summary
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
            transcript="\n".join(_format_message(m) for m in conversation),
        ),
        config=config,
    )
    return result.summary
