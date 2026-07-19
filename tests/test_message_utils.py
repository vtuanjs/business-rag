"""Tests for `ai_gateway.message_utils`'s tracing helpers
(`format_messages_for_trace`/`result_text`) — the rest of the module is
covered indirectly through `test_gateway.py`."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from ai_gateway.message_utils import format_messages_for_trace, result_text, was_truncated


class _Answer(BaseModel):
    value: str


class TestFormatMessagesForTrace:
    def test_string_prompt_passed_through(self):
        assert format_messages_for_trace("plain prompt") == "plain prompt"

    def test_renders_role_per_message_including_system_prompt(self):
        messages = [
            SystemMessage(content="You are a tutor."),
            HumanMessage(content="What is 2+2?"),
            AIMessage(content="It's 4."),
        ]
        rendered = format_messages_for_trace(messages)
        assert "SYSTEM: You are a tutor." in rendered
        assert "HUMAN: What is 2+2?" in rendered
        assert "AI: It's 4." in rendered

    def test_multimodal_content_list_renders_text_parts_only(self):
        messages = [
            HumanMessage(
                content=[
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                ]
            )
        ]
        rendered = format_messages_for_trace(messages)
        assert "describe this" in rendered
        assert "data:image" not in rendered


class TestResultText:
    def test_plain_text_reply(self):
        assert result_text(AIMessage(content="hello")) == "hello"

    def test_schema_reply_is_json(self):
        assert result_text(_Answer(value="42")) == '{"value":"42"}'

    def test_tool_call_reply_with_empty_content_shows_tool_calls(self):
        reply = AIMessage(
            content="",
            tool_calls=[{"name": "calculate", "args": {"expression": "2+2"}, "id": "call_1"}],
        )
        text = result_text(reply)
        assert text == "[tool_calls: calculate({'expression': '2+2'})]"

    def test_tool_call_reply_with_text_shows_both(self):
        reply = AIMessage(
            content="Let me compute that.",
            tool_calls=[{"name": "calculate", "args": {}, "id": "call_1"}],
        )
        text = result_text(reply)
        assert text.startswith("Let me compute that.\n[tool_calls:")

    def test_empty_reply_is_none(self):
        assert result_text(AIMessage(content="")) is None


class TestWasTruncated:
    def test_openai_length_finish_reason(self):
        reply = AIMessage(content="partial", response_metadata={"finish_reason": "length"})
        assert was_truncated(reply) is True

    def test_anthropic_max_tokens_stop_reason(self):
        reply = AIMessage(content="partial", response_metadata={"stop_reason": "max_tokens"})
        assert was_truncated(reply) is True

    def test_natural_stop_is_not_truncated(self):
        reply = AIMessage(content="done", response_metadata={"finish_reason": "stop"})
        assert was_truncated(reply) is False

    def test_missing_metadata_is_not_truncated(self):
        assert was_truncated(AIMessage(content="done")) is False
