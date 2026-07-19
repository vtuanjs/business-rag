"""Rolling-summary memory: the fold cursor (`condensed_message_count`) must
survive across turns, and `condense_history`'s tail must actually reset after a
fold. Regression guard for the bug where the graph node set the cursor on
`flow.state` but never returned it in the state delta, so the checkpointer
dropped it — every turn restored the default 0, re-condensed the whole history,
and folded on every turn once the thread went over budget."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agents import graph as graph_mod
from agents.memory import condense_history, summarize_for_handoff
from agents.state import RagState
from modules.summary import SummaryOutput


class _SpyGateway:
    def __init__(self, summary="folded summary"):
        self.chat_calls = 0
        self._summary = summary

    async def chat(self, messages, **kwargs):
        self.chat_calls += 1
        return SummaryOutput(summary=self._summary)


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


async def test_tool_payloads_do_not_count_toward_budget():
    """A large retrieval `ToolMessage` in the tail must not trip the token
    budget: only the visible conversation (user input + assistant output)
    counts, matching what the UI's context ring shows. Otherwise the fold
    fires on hidden retrieved-chunk bulk far below the intended budget."""

    class SpyGateway:
        def __init__(self):
            self.chat_calls = 0

        async def chat(self, messages, **kwargs):
            self.chat_calls += 1
            return SummaryOutput(summary="folded summary")

    gateway = SpyGateway()
    budget = 1_000  # ~4000 chars of conversation

    # Tiny conversation, but a huge tool payload (retrieved chunks) alongside
    # it. Under conversation-only accounting this is well under budget.
    messages = [
        HumanMessage(content="short question"),
        AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {}, "id": "c1"}]),
        ToolMessage(content="X" * 50_000, tool_call_id="c1", name="search_documents"),
        AIMessage(content="short answer"),
    ]
    summary, recent = await condense_history(
        messages,
        keep_recent_turns=0,  # token budget alone governs
        recent_history_token_budget=budget,
        gateway=gateway,
    )
    assert gateway.chat_calls == 0  # the 50k-char tool payload did NOT trigger a fold
    assert summary is None
    assert len(recent) == len(messages)

    # The same volume as actual assistant conversation text does fold.
    messages_as_dialogue = [
        HumanMessage(content="short question"),
        AIMessage(content="X" * 50_000),
    ]
    summary2, recent2 = await condense_history(
        messages_as_dialogue,
        keep_recent_turns=0,
        recent_history_token_budget=budget,
        gateway=gateway,
    )
    assert gateway.chat_calls == 1  # visible conversation over budget → folded
    assert summary2 == "folded summary"
    assert len(recent2) == 1


async def test_summarize_for_handoff_folds_everything_excluding_tools():
    """The carry-over summary (thread hit its hard cap) folds the whole
    thread — nothing kept verbatim — over the prior summary, and ignores tool
    machinery just like the rolling fold."""
    gateway = _SpyGateway(summary="handoff summary")
    messages = [
        HumanMessage(content="q1"),
        AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {}, "id": "c1"}]),
        ToolMessage(content="X" * 10_000, tool_call_id="c1", name="search_documents"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
        AIMessage(content="a2"),
    ]

    summary = await summarize_for_handoff(
        messages, existing_summary="earlier summary", gateway=gateway
    )

    assert gateway.chat_calls == 1
    assert summary == "handoff summary"


async def test_summarize_for_handoff_no_conversation_is_a_passthrough():
    """A thread with only its prior rolling summary (no fresh conversation to
    fold) returns that summary unchanged and makes no model call."""
    gateway = _SpyGateway()

    summary = await summarize_for_handoff(
        [ToolMessage(content="chunks", tool_call_id="c1", name="search_documents")],
        existing_summary="only the old summary",
        gateway=gateway,
    )

    assert gateway.chat_calls == 0
    assert summary == "only the old summary"


def _human(text, run_id=None):
    from agents.memory import REPLAY_KEY

    return HumanMessage(content=text, additional_kwargs={REPLAY_KEY: run_id} if run_id else {})


def _texts(messages):
    return [(type(m).__name__, m.content) for m in messages]


def test_dedupe_replayed_turns_collapses_same_run_id():
    """The Hatchet-Replay signature — the same run re-executed, so a second
    human message carrying the *same* run id + a fresh reply is appended —
    collapses to the last copy for the prompt."""
    from agents.memory import dedupe_replayed_turns

    messages = [
        _human("hi", run_id="run-A"),
        AIMessage(content="reply-1"),
        _human("hi", run_id="run-A"),
        AIMessage(content="reply-2"),
    ]

    assert _texts(dedupe_replayed_turns(messages)) == [
        ("HumanMessage", "hi"),
        ("AIMessage", "reply-2"),
    ]


def test_dedupe_replayed_turns_keeps_tool_machinery_of_last_copy():
    """A turn is the human message plus its reply *and* any tool-call/
    ToolMessage machinery up to the next human message — the whole last turn
    survives, the whole earlier one is dropped."""
    from agents.memory import dedupe_replayed_turns

    messages = [
        _human("q", run_id="run-A"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
        ToolMessage(content="old-chunks", tool_call_id="1", name="t"),
        AIMessage(content="answer-1"),
        _human("q", run_id="run-A"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "2"}]),
        ToolMessage(content="new-chunks", tool_call_id="2", name="t"),
        AIMessage(content="answer-2"),
    ]

    result = dedupe_replayed_turns(messages)

    assert [m.content for m in result if isinstance(m, ToolMessage)] == ["new-chunks"]
    assert result[-1].content == "answer-2"
    assert sum(isinstance(m, HumanMessage) for m in result) == 1


def test_dedupe_replayed_turns_keeps_genuine_reask_with_same_text():
    """A user who legitimately re-asks the identical question is a *different*
    run, so its run id differs and both turns are kept — the safety property
    keying on the run id (not the text) buys over content matching."""
    from agents.memory import dedupe_replayed_turns

    messages = [
        _human("what's the status?", run_id="run-A"),
        AIMessage(content="a1"),
        _human("what's the status?", run_id="run-B"),
        AIMessage(content="a2"),
    ]

    assert dedupe_replayed_turns(messages) == messages


def test_dedupe_replayed_turns_ignores_untagged_messages():
    """A human message with no run-id tag (a pre-feature message, or a
    non-task path) never collapses, even against an identical neighbour."""
    from agents.memory import dedupe_replayed_turns

    messages = [
        HumanMessage(content="hi"),
        AIMessage(content="a1"),
        HumanMessage(content="hi"),
        AIMessage(content="a2"),
    ]

    assert dedupe_replayed_turns(messages) == messages


def test_dedupe_replayed_turns_collapses_chain_of_replays():
    """Replaying the same run twice still collapses to the single newest copy
    (keep-last applied transitively)."""
    from agents.memory import dedupe_replayed_turns

    messages = [
        _human("hi", run_id="run-A"),
        AIMessage(content="r1"),
        _human("hi", run_id="run-A"),
        AIMessage(content="r2"),
        _human("hi", run_id="run-A"),
        AIMessage(content="r3"),
    ]

    assert _texts(dedupe_replayed_turns(messages)) == [
        ("HumanMessage", "hi"),
        ("AIMessage", "r3"),
    ]
