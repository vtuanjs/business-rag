"""RagFlow's per-turn context-usage bookkeeping on RagState — the numbers the
web UI's context-window ring reads off the "done" SSE event (see
api.service.stream_chat_events). `total_tokens_used` is a character-count
token estimate over the whole thread's content (every user turn plus every
assistant reply), recomputed from scratch each turn — deliberately NOT a sum
of provider-billed tokens across gateway calls, since a call's billed input
already includes the whole history as its prompt (summing would
multiply-count the same messages). `context_window` is whichever model
actually answered the turn's published context-window ceiling.

Exercised at the unit level (RagFlow._track_answering_model/_finalize_usage,
called right after each real gateway call) rather than through the full
chat_reply tool-loop/router orchestration, which tests/test_tool_router.py
already covers with a non-token-aware ScriptedGateway."""

from langchain_core.messages import AIMessage, HumanMessage

from agents.context import RagContext
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from tests.test_gateway import FakeClient, make_gateway


def _flow(state: RagState, gateway) -> RagFlow:
    return RagFlow(state, RagContext(), gateway=gateway)


async def test_finalize_usage_estimates_tokens_from_history_content():
    clients = {"openai:openai/gpt-4o-mini": FakeClient()}
    gateway = make_gateway(clients)
    history = [HumanMessage(content="x" * 40)]
    flow = _flow(RagState(messages=history), gateway)

    await gateway.chat("hi", model_chain=["openai:openai/gpt-4o-mini"])
    flow._track_answering_model()
    produced = [AIMessage(content="y" * 20)]
    flow._finalize_usage(history, produced)

    # 60 chars total (40 + 20) at the shared ~4-chars/token estimate.
    assert flow.state.total_tokens_used == 15
    assert flow.state.context_window == 128_000  # Model.GPT_4O_MINI's published window


async def test_finalize_usage_ignores_provider_billed_tokens_entirely():
    # A FakeClient reporting a huge billed usage must not influence
    # total_tokens_used at all — only the actual message content does.
    clients = {
        "openai:openai/gpt-4o-mini": FakeClient(
            usage_metadata={"input_tokens": 999_999, "output_tokens": 999_999, "total_tokens": 2}
        )
    }
    gateway = make_gateway(clients)
    history = [HumanMessage(content="x" * 8)]
    flow = _flow(RagState(messages=history), gateway)

    await gateway.chat("hi", model_chain=["openai:openai/gpt-4o-mini"])
    flow._track_answering_model()
    produced = [AIMessage(content="y" * 4)]
    flow._finalize_usage(history, produced)

    assert flow.state.total_tokens_used == 3  # (8 + 4) // 4, nowhere near 999,999


async def test_finalize_usage_recomputes_rather_than_accumulates_across_turns():
    clients = {"openai:openai/gpt-4o-mini": FakeClient()}
    gateway = make_gateway(clients)
    state = RagState(messages=[HumanMessage(content="x" * 40)])

    first_turn = _flow(state, gateway)
    await gateway.chat("hi", model_chain=["openai:openai/gpt-4o-mini"])
    first_turn._track_answering_model()
    first_turn._finalize_usage(state.messages, [AIMessage(content="y" * 20)])
    assert first_turn.state.total_tokens_used == 15  # 60 chars // 4

    # Second turn's history now includes the first turn's reply too — the
    # estimate is recomputed over the whole (larger) thread, not incremented
    # on top of the prior turn's number.
    second_history = list(first_turn.state.messages) + [
        AIMessage(content="y" * 20),
        HumanMessage(content="x" * 40),
    ]
    second_turn = _flow(first_turn.state, gateway)
    await gateway.chat("hi", model_chain=["openai:openai/gpt-4o-mini"])
    second_turn._track_answering_model()
    second_turn._finalize_usage(second_history, [AIMessage(content="y" * 20)])

    # 40 (turn 1 user) + 20 (turn 1 reply) + 40 (turn 2 user) + 20 (turn 2
    # reply) = 120 chars // 4 = 30 — not 15 + 15.
    assert second_turn.state.total_tokens_used == 30


async def test_finalize_usage_without_any_call_leaves_context_window_unset():
    gateway = make_gateway({})
    history = [HumanMessage(content="hi")]
    flow = _flow(RagState(messages=history), gateway)

    flow._finalize_usage(history, [])

    assert flow.state.total_tokens_used == 0
    assert flow.state.context_window is None
