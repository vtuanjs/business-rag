"""`RagFlow._recent_turns_context` renders the last few turns before the
current one for `search_history_context_var` — the disambiguation context
query expansion/HyDE uses so an ambiguous follow-up (e.g. referencing an
entity from two turns back) isn't just expanded/HyDE'd as an ambiguous
string. See `tools.documents.search.history_context_var`'s docstring."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agents.flows.rag_flow import (
    _QUERY_EXPANSION_HISTORY_TURN_CHARS,
    _QUERY_EXPANSION_HISTORY_TURNS,
    RagFlow,
)


def test_renders_prior_turns_excluding_the_current_one():
    history = [
        HumanMessage(content="What is our data retention policy for backup logs?"),
        AIMessage(content="Backup logs are retained for 6 months."),
        HumanMessage(content="And what about audit trail logs?"),
    ]
    rendered = RagFlow._recent_turns_context(history)
    assert rendered == (
        "Human: What is our data retention policy for backup logs?\n"
        "Assistant: Backup logs are retained for 6 months."
    )


def test_no_prior_turns_returns_none():
    assert RagFlow._recent_turns_context([HumanMessage(content="q")]) is None
    assert RagFlow._recent_turns_context([]) is None


def test_ignores_tool_messages_and_caps_turn_count():
    history = []
    for i in range(_QUERY_EXPANSION_HISTORY_TURNS + 2):
        history.append(HumanMessage(content=f"question {i}"))
        history.append(ToolMessage(content="tool output", tool_call_id=str(i), name="a_tool"))
        history.append(AIMessage(content=f"answer {i}"))
    history.append(HumanMessage(content="current question"))

    rendered = RagFlow._recent_turns_context(history)

    assert "tool output" not in rendered
    assert "current question" not in rendered
    assert rendered.count("\n") + 1 == _QUERY_EXPANSION_HISTORY_TURNS


def test_caps_each_turn_length():
    long_text = "x" * (_QUERY_EXPANSION_HISTORY_TURN_CHARS + 50)
    history = [HumanMessage(content=long_text), HumanMessage(content="current")]
    rendered = RagFlow._recent_turns_context(history)
    assert rendered == f"Human: {'x' * _QUERY_EXPANSION_HISTORY_TURN_CHARS}"
