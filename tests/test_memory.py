"""Tests for rolling-summary memory: agents.memory."""

from langchain_core.messages import AIMessage, HumanMessage

from agents.context import TutorContext
from agents.flows.tutor_flow import TutorFlow
from agents.memory import condense_history
from agents.state import RoutingCommand, TutorState
from modules.summary import SummaryOutput
from settings import TutorSettings


def _use_settings(monkeypatch, **overrides):
    """Point agents.memory's settings lookup at a fixed TutorSettings, so
    flow-level tests don't depend on the real .env-derived defaults."""
    import agents.memory as memory_module

    settings = TutorSettings(_env_file=None, **overrides)
    monkeypatch.setattr(memory_module, "get_tutor_settings", lambda: settings)


class ScriptedGateway:
    """Same scripted-reply stub as test_tool_loop.py, reused here."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _turns(n):
    messages = []
    for i in range(n):
        messages.append(HumanMessage(content=f"question {i}"))
        messages.append(AIMessage(content=f"answer {i}"))
    return messages


class RaisingGateway:
    async def chat(self, messages, **kwargs):
        raise AssertionError("gateway must not be called below the keep_recent_turns threshold")


async def test_below_threshold_is_a_passthrough_with_no_gateway_call():
    messages = _turns(3)  # 6 messages, under the default keep_recent_turns=10
    summary, recent = await condense_history(
        messages, existing_summary="prior summary", gateway=RaisingGateway()
    )
    assert summary == "prior summary"
    assert recent == messages


async def test_summarizing_status_emitted_only_when_condensing(monkeypatch):
    import agents.memory as memory_module

    emitted = []
    monkeypatch.setattr(memory_module, "emit_status", lambda stage, **f: emitted.append(stage))

    # Below threshold: passthrough, no SUMMARIZING status.
    await condense_history(_turns(3), keep_recent_turns=10, gateway=RaisingGateway())
    assert emitted == []

    # Above threshold: a real summary call runs, so SUMMARIZING is emitted.
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])
    await condense_history(_turns(8), keep_recent_turns=10, gateway=gateway)
    assert emitted == [memory_module.StatusStage.SUMMARIZING]


async def test_above_threshold_condenses_older_messages_and_keeps_only_newest_verbatim():
    messages = _turns(8)  # 16 messages, keep_recent_turns=10
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])

    summary, recent = await condense_history(
        messages, keep_recent_turns=10, existing_summary=None, gateway=gateway
    )

    assert summary == "condensed"
    # Batch fold: only the newest message (this turn's own question) stays
    # verbatim, not a sliding last-N window.
    assert recent == messages[-1:]
    assert len(gateway.calls) == 1
    sent = gateway.calls[0]["messages"]
    # The human turn carries the rendered transcript of the condensed chunk.
    transcript = sent[-1].content
    assert "question 0" in transcript
    assert "answer 0" in transcript
    # Recent turns kept verbatim must not leak into what was condensed.
    assert "answer 7" not in transcript


async def test_existing_summary_is_folded_into_the_module_call():
    messages = _turns(8)
    gateway = ScriptedGateway([SummaryOutput(summary="new summary")])

    summary, _ = await condense_history(
        messages, keep_recent_turns=10, existing_summary="old summary", gateway=gateway
    )

    assert summary == "new summary"
    sent = gateway.calls[0]["messages"]
    assert "old summary" in sent[-1].content


async def test_chat_reply_persists_summary_onto_state_when_condensed(monkeypatch):
    # Pin the fold trigger low, as the sibling chat_reply tests below do, so
    # this deterministically condenses regardless of real-world default tuning.
    _use_settings(monkeypatch, keep_recent_turns=10, recent_history_token_budget=1_000_000)

    long_history = _turns(8)
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=long_history)
    context = TutorContext()
    gateway = ScriptedGateway(
        [SummaryOutput(summary="rolled up"), AIMessage(content="final reply")]
    )
    flow = TutorFlow(state, context, gateway=gateway)

    replies = await flow.chat_reply()

    assert replies[-1].content == "final reply"
    assert state.chat_summary == "rolled up"
    # The final chat call must only see the summary + recent turns, not the
    # full 16-message history.
    final_call_messages = gateway.calls[-1]["messages"]
    assert any(
        isinstance(m, type(final_call_messages[0]))
        and getattr(m, "content", "") == "Conversation so far (summary):\nrolled up"
        for m in final_call_messages
    )


async def test_token_budget_condenses_even_under_the_turn_count_threshold():
    # Only 2 messages (well under keep_recent_turns=10), but one is huge —
    # the token-budget cap, not the turn-count cap, must trigger the fold.
    messages = [HumanMessage(content="x" * 20_000), AIMessage(content="ok")]
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])

    summary, recent = await condense_history(
        messages,
        keep_recent_turns=10,
        recent_history_token_budget=100,
        existing_summary=None,
        gateway=gateway,
    )

    assert summary == "condensed"
    assert recent == [messages[-1]]  # the huge message was folded away
    assert len(gateway.calls) == 1


async def test_token_budget_never_folds_away_the_single_most_recent_message():
    # Even a message that alone blows the budget stays verbatim — nothing to
    # fold it against without losing it entirely.
    messages = [HumanMessage(content="x" * 20_000)]
    result = await condense_history(
        messages, keep_recent_turns=10, recent_history_token_budget=1, gateway=RaisingGateway()
    )
    assert result == (None, messages)


async def test_token_budget_cadence_is_content_driven_not_turn_count():
    # A large token budget with the turn-count fallback disabled (0): fold
    # cadence tracks estimated size alone, batching rather than firing on
    # every turn once past it.
    small_turn = [HumanMessage(content="hi"), AIMessage(content="hi")]  # ~8 tokens/turn

    # Still comfortably under budget after 3 small turns: no gateway call.
    summary, recent = await condense_history(
        small_turn * 3,
        keep_recent_turns=0,
        recent_history_token_budget=1000,
        existing_summary=None,
        gateway=RaisingGateway(),
    )
    assert summary is None
    assert recent == small_turn * 3

    # A single oversized turn pushes the same history over budget -> one
    # batch fold, not a partial shrink.
    big_turn = [HumanMessage(content="x" * 5000), AIMessage(content="y" * 5000)]
    gateway = ScriptedGateway([SummaryOutput(summary="condensed")])
    summary, recent = await condense_history(
        small_turn * 3 + big_turn,
        keep_recent_turns=0,
        recent_history_token_budget=1000,
        existing_summary=None,
        gateway=gateway,
    )
    assert summary == "condensed"
    assert recent == [big_turn[-1]]  # batched down to the newest message only
    assert len(gateway.calls) == 1


async def test_chat_reply_only_condenses_the_unfolded_tail_on_later_turns(monkeypatch):
    # Pin the fallback turn-count trigger at 10 (with an unreachable token
    # budget) so the fold cadence in this test is deterministic and not
    # dependent on real-world default tuning.
    _use_settings(monkeypatch, keep_recent_turns=10, recent_history_token_budget=1_000_000)

    # First turn: 16 messages, past keep_recent_turns=10 -> one batch fold,
    # keeping only the newest message verbatim.
    long_history = _turns(8)
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=long_history)
    context = TutorContext()
    gateway = ScriptedGateway(
        [SummaryOutput(summary="rolled up"), AIMessage(content="first reply")]
    )
    flow = TutorFlow(state, context, gateway=gateway)
    await flow.chat_reply()

    assert state.chat_summary == "rolled up"
    assert state.condensed_message_count == len(long_history) - 1

    # Second turn: one more exchange appended. Unfolded tail is now only 3
    # messages (the prior kept-verbatim message + this new exchange) — well
    # under keep_recent_turns=10, so no new fold call should happen at all.
    state.messages = state.messages + _turns(1)
    gateway.replies = [AIMessage(content="second reply")]
    gateway.calls.clear()
    await flow.chat_reply()

    assert len(gateway.calls) == 1  # only the chat reply call, no summary call
    assert state.chat_summary == "rolled up"  # unchanged, no re-fold this turn
    assert state.condensed_message_count == len(long_history) - 1  # unchanged


async def test_chat_reply_batch_folds_again_once_the_unfolded_tail_refills(monkeypatch):
    _use_settings(monkeypatch, keep_recent_turns=10, recent_history_token_budget=1_000_000)

    # Start already past one fold: a prior summary + a short kept-verbatim
    # tail, matching what test_..._on_later_turns leaves behind.
    kept = _turns(1)  # 2 messages kept verbatim from a prior fold
    state = TutorState(
        routing_command=RoutingCommand.CHAT,
        messages=kept,
        chat_summary="rolled up",
        condensed_message_count=0,
    )
    context = TutorContext()
    flow = TutorFlow(state, context, gateway=ScriptedGateway([]))

    # Grow the unfolded tail past keep_recent_turns=10 across several turns
    # without a fold firing early, then confirm the next turn does fold.
    while len(state.messages) - state.condensed_message_count <= 10:
        state.messages = state.messages + _turns(1)
    flow.gateway.replies = [SummaryOutput(summary="rolled up again"), AIMessage(content="reply")]

    await flow.chat_reply()

    assert state.chat_summary == "rolled up again"
    assert state.condensed_message_count == len(state.messages) - 1
    summary_call_messages = flow.gateway.calls[0]["messages"]
    assert "rolled up" in summary_call_messages[-1].content  # prior summary carried forward


async def test_chat_reply_leaves_summary_none_for_short_threads():
    state = TutorState(routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content="hi")])
    context = TutorContext()
    gateway = ScriptedGateway([AIMessage(content="hello!")])
    flow = TutorFlow(state, context, gateway=gateway)

    await flow.chat_reply()

    assert state.chat_summary is None
    assert len(gateway.calls) == 1  # no summary module call happened
