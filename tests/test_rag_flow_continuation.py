"""RagFlow's answer-continuation loop: when a final answer stops because it
hit `chat_max_tokens` (not because it was finished), auto-continue it up to
`RagContext.chat_max_continuations` times, always re-prompting the *same*
model that produced the truncated part so the tail doesn't switch
provider/style mid-answer (see `RagFlow._continue_if_truncated_*`).

Exercised at the unit level against the helpers directly with a real
`AIGateway` + scripted `FakeClient`s (so `_track_answering_model` /
`get_last_call_usage` behave end-to-end), rather than through the whole
chat_reply tool loop."""

from langchain_core.messages import AIMessage, HumanMessage

from agents.context import RagContext
from agents.flows import rag_flow as rag_flow_module
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from tests.test_gateway import FakeClient, make_gateway

_MODEL = "openai:gpt-4o-mini"
_LENGTH = {"finish_reason": "length"}
_STOP = {"finish_reason": "stop"}


def _flow(gateway, *, max_continuations: int) -> RagFlow:
    flow = RagFlow(
        RagState(messages=[HumanMessage(content="q")]),
        RagContext(chat_max_continuations=max_continuations),
        gateway=gateway,
    )
    # As if the round that produced the truncated reply just ran on this model.
    flow._last_model_id = _MODEL
    return flow


def _truncated(text: str) -> AIMessage:
    return AIMessage(content=text, response_metadata=_LENGTH)


async def test_continuation_off_by_default_keeps_truncated_reply():
    gateway = make_gateway({_MODEL: FakeClient(reply="MORE", response_metadata=_STOP)})
    flow = _flow(gateway, max_continuations=0)

    out = await flow._continue_if_truncated_buffered(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "A"


async def test_buffered_continuation_appends_until_natural_stop():
    client = FakeClient(reply="MORE", response_metadata=_STOP)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=3)

    out = await flow._continue_if_truncated_buffered(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "AMORE"
    assert client.calls == 1  # stopped as soon as the continuation finished naturally
    # response_metadata cleared so the stitched answer no longer looks truncated.
    assert out.response_metadata == {}


async def test_buffered_continuation_respects_budget_when_every_part_truncates():
    client = FakeClient(reply="X", response_metadata=_LENGTH)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=2)

    out = await flow._continue_if_truncated_buffered(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "AXX"  # original + exactly 2 continuations, no runaway
    assert client.calls == 2


async def test_buffered_continuation_pins_the_same_model():
    client = FakeClient(reply="MORE", response_metadata=_STOP)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=1)

    captured = {}
    original = gateway.chat

    async def _spy(messages, **kwargs):
        captured["model_chain"] = kwargs.get("model_chain")
        return await original(messages, **kwargs)

    gateway.chat = _spy

    await flow._continue_if_truncated_buffered([HumanMessage(content="q")], _truncated("A"), None)

    assert captured["model_chain"] == [_MODEL]


async def test_buffered_continuation_keeps_partial_when_pinned_model_unavailable():
    # The pinned model fails every attempt -> GatewayError -> keep the partial
    # rather than fall through to a different model mid-answer.
    client = FakeClient(failures=99)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=2)

    out = await flow._continue_if_truncated_buffered(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "A"


async def test_buffered_no_continuation_when_reply_not_truncated():
    client = FakeClient(reply="MORE", response_metadata=_STOP)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=3)

    finished = AIMessage(content="A", response_metadata=_STOP)
    out = await flow._continue_if_truncated_buffered([HumanMessage(content="q")], finished, None)

    assert out.content == "A"
    assert client.calls == 0  # never called the model at all


async def test_streamed_continuation_appends_and_emits_tokens(monkeypatch):
    emitted: list[str] = []
    monkeypatch.setattr(rag_flow_module, "emit_token", emitted.append)

    client = FakeClient(stream_chunks=["MO", "RE"], response_metadata=_STOP)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=2)

    out = await flow._continue_if_truncated_streamed(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "AMORE"
    assert emitted == ["MO", "RE"]  # the tail streamed live to the client
    assert out.response_metadata == {}


async def test_streamed_continuation_respects_budget_when_every_part_truncates(monkeypatch):
    monkeypatch.setattr(rag_flow_module, "emit_token", lambda _t: None)

    client = FakeClient(stream_chunks=["X"], response_metadata=_LENGTH)
    gateway = make_gateway({_MODEL: client})
    flow = _flow(gateway, max_continuations=2)

    out = await flow._continue_if_truncated_streamed(
        [HumanMessage(content="q")], _truncated("A"), None
    )

    assert out.content == "AXX"
    assert client.calls == 2
