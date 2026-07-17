"""Rolling-summary memory: the fold cursor (`condensed_message_count`) must
survive across turns, and `condense_history`'s tail must actually reset after a
fold. Regression guard for the bug where the graph node set the cursor on
`flow.state` but never returned it in the state delta, so the checkpointer
dropped it — every turn restored the default 0, re-condensed the whole history,
and folded on every turn once the thread went over budget."""

from langchain_core.messages import AIMessage, HumanMessage

from agents import graph as graph_mod
from agents.memory import condense_history
from agents.state import RagState
from modules.summary import SummaryOutput


class _FakeRuntime:
    context = None


async def test_chat_node_persists_condensed_message_count(monkeypatch):
    """The chat node must surface `condensed_message_count` in its returned
    delta so the checkpointer persists the fold cursor across turns."""

    class FakeFlow:
        def __init__(self, state, context):
            self.state = state

        async def chat_reply(self):
            # Simulate a fold having advanced the cursor + written a summary.
            self.state.condensed_message_count = 7
            self.state.chat_summary = "rolling summary"
            return [AIMessage(content="answer")]

    monkeypatch.setattr(graph_mod, "RagFlow", FakeFlow)

    state = RagState(messages=[HumanMessage(content="question")])
    delta = await graph_mod.chat(state, _FakeRuntime())

    assert delta["condensed_message_count"] == 7
    assert delta["chat_summary"] == "rolling summary"


async def test_condense_history_tail_resets_and_does_not_refold(monkeypatch):
    """With the cursor persisted, a turn that only added a small tail past a
    prior fold stays verbatim instead of folding again every turn."""

    class SpyGateway:
        def __init__(self):
            self.chat_calls = 0

        async def chat(self, messages, **kwargs):
            self.chat_calls += 1
            return SummaryOutput(summary="folded summary")

    gateway = SpyGateway()

    # Ten small messages: over the count ceiling, so a fold happens.
    messages = [HumanMessage(content=f"m{i}") for i in range(10)]
    summary, recent = await condense_history(
        messages,
        keep_recent_turns=5,
        recent_history_token_budget=10_000,
        gateway=gateway,
    )
    assert gateway.chat_calls == 1  # folded once
    assert summary == "folded summary"
    assert len(recent) == 1  # tail reset to the newest message

    # Next turn: caller feeds only the unfolded tail (the kept message plus a
    # couple of new small ones) — under both caps, so no fold, no model call.
    unfolded_tail = recent + [HumanMessage(content="new1"), HumanMessage(content="new2")]
    summary2, recent2 = await condense_history(
        unfolded_tail,
        keep_recent_turns=5,
        recent_history_token_budget=10_000,
        existing_summary=summary,
        gateway=gateway,
    )
    assert gateway.chat_calls == 1  # unchanged — did NOT refold
    assert summary2 == summary
    assert len(recent2) == len(unfolded_tail)
