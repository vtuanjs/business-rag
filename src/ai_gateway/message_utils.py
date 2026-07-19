"""Pure helpers that inspect or transform a message list before it reaches a
provider client — no provider SDK calls, no gateway state."""

import logging
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from ai_gateway.providers import Provider
from pkg.utils import wrap_untrusted_data

logger = logging.getLogger(__name__)


def was_truncated(message: BaseMessage) -> bool:
    """True if the provider stopped this completion because it hit the
    output-token cap, rather than finishing the answer. Normalizes the
    per-provider signal so callers (the continuation loop in `RagFlow`) don't
    special-case each one: OpenAI-wire reports `finish_reason == "length"`,
    Anthropic reports `stop_reason == "max_tokens"`, both under
    `response_metadata`. A message with no metadata (or an unknown reason)
    reads as *not* truncated — continuation only ever fires on a positive
    signal, never speculatively."""
    metadata = getattr(message, "response_metadata", None) or {}
    return metadata.get("finish_reason") == "length" or metadata.get("stop_reason") == "max_tokens"


def messages_have_image(messages: Sequence[BaseMessage] | str) -> bool:
    """True if any message's content is a multimodal block list containing
    an image part — the same implicit-trigger style as `tools=` already
    uses to narrow the chain, so callers don't need a separate flag."""
    if isinstance(messages, str):
        return False
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("image_url", "image"):
                return True
    return False


def latest_human_text(messages: Sequence[BaseMessage] | str) -> str:
    """The newest `HumanMessage`'s plain text (dropping non-text parts of a
    multimodal content list) — used to judge a call's cacheability
    (`pkg.utils.is_meaningful_query`) on the actual question asked, not
    `prompt_chars`' full-prompt length, which always includes a system
    prompt long enough to pass any length check regardless of how short or
    generic the human turn was."""
    if isinstance(messages, str):
        return messages
    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
    return ""


def prompt_chars(messages: Sequence[BaseMessage] | str) -> int:
    """Total character length of a message list's content — a cheap,
    provider-independent proxy for prompt size, logged per call so growth
    (e.g. an unbounded chat history) is visible before it becomes a token
    budget problem. Multimodal blocks contribute their text parts only; a
    prompt-injection or image block isn't budget-relevant character volume."""
    if isinstance(messages, str):
        return len(messages)
    total = 0
    for message in messages:
        content = getattr(message, "content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    total += len(block["text"])
    return total


def usage_from_result(result: Any) -> tuple[int | None, int | None]:
    """(input_tokens, output_tokens) from an AIMessage's `usage_metadata`, or
    (None, None) for schema/tool results (a BaseModel, not an AIMessage) or
    providers that don't report usage. The latter case (an `AIMessage` with
    no/empty `usage_metadata`) is logged — it silently zeroes out `cost_usd`
    (`gateway.estimate_cost_usd` bails without token counts) and is otherwise
    invisible outside a manual trace inspection."""
    usage = getattr(result, "usage_metadata", None)
    if not usage:
        if isinstance(result, AIMessage):
            logger.warning(
                "AIMessage returned with no usage_metadata; cost_usd will be unavailable "
                "for this attempt (provider omitted or mis-shaped its usage response)"
            )
        return None, None
    return usage.get("input_tokens"), usage.get("output_tokens")


def wrap_tool_outputs(messages: Sequence[BaseMessage] | str) -> Sequence[BaseMessage] | str:
    """Delimit every `ToolMessage`'s content as untrusted data before it
    reaches a provider — defense-in-depth against indirect prompt injection
    (a tool result that echoes back text containing an override phrase).
    Applied here, the single choke point every call passes through, rather
    than at each `ToolMessage`-constructing call site, so callers that reuse
    a tool observation's raw `content` for other purposes (e.g. relaying a
    tool result verbatim to the user) are unaffected — only the copy
    sent to the provider is wrapped. Returns a new list; never mutates the
    caller's messages, for the same reason `apply_prompt_caching` doesn't."""
    if isinstance(messages, str):
        return messages
    result = list(messages)
    for i, message in enumerate(result):
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            result[i] = ToolMessage(
                content=wrap_untrusted_data(message.content),
                tool_call_id=message.tool_call_id,
                name=message.name,
            )
    return result


def apply_prompt_caching(
    messages: Sequence[BaseMessage] | str, provider_enum: Provider | None
) -> Sequence[BaseMessage] | str:
    """Mark the static system-prompt prefix cacheable for providers with
    explicit prompt caching (Anthropic today; a silent no-op elsewhere).

    Every caller builds messages with the system prompt first and dynamic
    content (history, the newest user turn) after — see
    `.claude/rules/architecture.md`'s flow/module layering — so the first
    `SystemMessage` is the one block guaranteed byte-identical across repeat
    calls, and the only one this marks. Returns a new list; never mutates
    the caller's messages, since the same object is reused across fallback
    attempts to other providers.
    """
    if provider_enum != Provider.ANTHROPIC or isinstance(messages, str):
        return messages
    result = list(messages)
    for i, message in enumerate(result):
        if not isinstance(message, SystemMessage):
            continue
        content = message.content
        if isinstance(content, str):
            blocks: list[Any] = [{"type": "text", "text": content}]
        else:
            blocks = [dict(block) if isinstance(block, dict) else block for block in content]
        if blocks and isinstance(blocks[-1], dict):
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
        result[i] = SystemMessage(content=blocks)
        break
    return result


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content) if content else ""


def format_messages_for_trace(messages: Sequence[BaseMessage] | str) -> str:
    """Human-readable rendering of an entire message list — "ROLE: text" per
    message (system prompt included), blank-line separated — for tracing
    (`ai_gateway.tracing.CallEvent.input`). Distinct from the flow-level
    `observability.otel.update_current_observation`, which only ever
    captures the latest user turn's text: this renders the *exact* prompt
    one gateway attempt saw, system prompt and history included, since
    that's what a `MODEL_ATTEMPT` span exists to explain. The caller
    (`AIGateway.chat`/`stream`) passes the pre-`wrap_tool_outputs`/
    `apply_prompt_caching` messages — same content, without those wire-format
    wrappers cluttering the trace."""
    if isinstance(messages, str):
        return messages
    lines = [
        f"{message.__class__.__name__.removesuffix('Message').upper() or 'MESSAGE'}: "
        f"{_content_text(message.content)}"
        for message in messages
    ]
    return "\n\n".join(lines)


def result_text(result: Any) -> str | None:
    """Human-readable text of a `chat()`/`_invoke_with_retry` result, for
    tracing (`CallEvent.output`) — an `AIMessage`'s content, or a structured
    `BaseModel`'s JSON. When the model's whole reply *is* a tool-call
    request (common: `content` is empty, the request lives in
    `tool_calls`), that's rendered too — this is the one place a
    `model_attempt` span shows what the model actually decided to call,
    standing in for the `PydanticToolsParser`-style parsing step LangChain
    runs internally, which this project doesn't auto-instrument (ADR 0008 —
    see `ai_gateway.tracing.trace_callbacks`).

    Checked in this order, not `isinstance(result, BaseModel)` first: a
    LangChain `AIMessage`/`AIMessageChunk` *is itself* a `BaseModel`
    subclass, so that check alone would dump its full internal JSON
    (`additional_kwargs`, `response_metadata`, ...) instead of just the
    reply text — `content`/`tool_calls` are only ever present on a message,
    never on a `schema=` structured-output instance, so checking for them
    first disambiguates the two."""
    content = getattr(result, "content", None)
    tool_calls = getattr(result, "tool_calls", None)
    if content is None and tool_calls is None:
        if isinstance(result, BaseModel):
            return result.model_dump_json()
        return None
    text = _content_text(content)
    if tool_calls:
        calls = "; ".join(f"{call.get('name')}({call.get('args')})" for call in tool_calls)
        return f"{text}\n[tool_calls: {calls}]" if text else f"[tool_calls: {calls}]"
    return text or None
