"""Graph-level tests: routing and state validation, with flows stubbed out."""

import pytest
from langchain_core.messages import HumanMessage

from agents.flows import tutor_flow
from agents.graph import graph
from agents.state import RoutingCommand, TutorState
from modules.hint import HintOutput
from modules.solution import SolutionOutput


class StubFlow:
    def __init__(self, state, context, gateway=None):
        self.state = state

    async def generate_hints(self):
        return HintOutput(hints=[f"hint for: {self.state.question}"])

    async def generate_solution(self):
        return SolutionOutput(overview="o", steps=["s1"], final_answer="42")

    async def chat_reply(self):
        from langchain_core.messages import AIMessage

        return [AIMessage(content="chat reply")]


@pytest.fixture(autouse=True)
def stub_flow(monkeypatch):
    monkeypatch.setattr(tutor_flow, "TutorFlow", StubFlow)
    monkeypatch.setattr("agents.graph.TutorFlow", StubFlow)


async def test_hint_command_routes_to_hint_node():
    state = TutorState(routing_command=RoutingCommand.HINT, question="What is 2+2?")
    result = await graph.ainvoke(state)
    assert result["hints"].hints == ["hint for: What is 2+2?"]
    assert result.get("solution") is None


async def test_solution_command_routes_to_solution_node():
    state = TutorState(routing_command=RoutingCommand.SOLUTION, question="What is 2+2?")
    result = await graph.ainvoke(state)
    assert result["solution"].final_answer == "42"
    assert result.get("hints") is None


async def test_chat_command_appends_reply_to_messages():
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content="hello")]
    )
    result = await graph.ainvoke(state)
    assert len(result["messages"]) == 2
    assert result["messages"][-1].content == "chat reply"


def test_hint_command_requires_question():
    with pytest.raises(ValueError, match="requires 'question'"):
        TutorState(routing_command=RoutingCommand.HINT)


def test_chat_command_requires_messages():
    with pytest.raises(ValueError, match="requires at least one message"):
        TutorState(routing_command=RoutingCommand.CHAT)
