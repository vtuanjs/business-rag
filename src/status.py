"""Best-effort progress events for the chat UI's live status line.

Uses LangGraph's custom stream channel (`get_stream_writer`) so a running
flow or tool can report what it's doing (routing, searching, answering)
without coupling to how — or whether — the caller consumes it. Lives at the
package root, not under `agents/`, so both the flow layer and the tools
layer can import it without crossing the flows -> tools import direction.
`get_stream_writer` raises outside a graph run (e.g. plain unit tests
calling `RagFlow` directly), so `emit_status` swallows that and becomes a
no-op there. It also raises a plain `KeyError` when called inside a
Runnable's config context that isn't a full Pregel graph run (e.g. a
`BaseTool.ainvoke()` called directly in a test, outside any graph) — that
case is a no-op too.
"""

from enum import StrEnum

from langgraph.config import get_stream_writer


class StatusStage(StrEnum):
    """The chat lifecycle stages `emit_status` reports, streamed to the
    client as `{"event": "status", ...}` (`api/app.py`'s `chat_stream`).
    `StrEnum` so `json.dumps` on the emitted payload still serializes a
    member as its plain string value."""

    ORCHESTRATING = "routing"
    # Emitted by agents.memory.condense_history only when a
    # thread has grown past keep_recent_turns and older turns are actually
    # being folded into the rolling summary (a real SummaryModule LLM call) —
    # the no-op passthrough below that threshold emits nothing.
    SUMMARIZING = "summarizing"
    # Emitted by tools.router.ToolRouter.select_tools while 2-layer
    # routing picks this turn's tools (embedding lookups + a RouterModule
    # confirmation call). Skipped on the raw-tool-name bypass, which does no
    # routing work. This is the "choosing which tool/domain" step.
    SELECTING_TOOLS = "selecting_tools"
    # Emitted around a tool call in the agent graph's bounded loop
    # (agents.graph) — covers search_documents and any routed
    # business-data tool call alike.
    CALLING_TOOL = "calling_tool"
    ANSWERING = "answering"


def emit_status(status: StatusStage, **fields: str) -> None:
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        return
    writer({"status": status, **fields})


def emit_token(token: str) -> None:
    """Push one real streamed text chunk onto the same custom channel as
    `emit_status`, for the one `RagFlow.chat_reply` call site that streams
    the model's reply instead of generating it in one shot (see
    `api/service.py`'s `stream_chat_events`, which relays these directly as
    `token` SSE events instead of chunking the final text after the fact).
    Same no-op-outside-a-graph-run behavior as `emit_status`."""
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        return
    writer({"token": token})
