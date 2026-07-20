"""The RAG chat graph: one leaf node wrapping `RagFlow.chat_reply`.

The client calls the same thread repeatedly with new messages; LangGraph
checkpointing keeps the thread state (messages, rolling summary) between
calls.

    START --> chat --> END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agents.context import RagContext
from agents.flows.rag_flow import RagFlow
from agents.state import RagState
from settings import get_settings
from task_type import TaskType


def _message_content_len(message: object) -> int:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return len(content) if isinstance(content, str) else 0


def default_context(state: RagState) -> RagContext:
    """Context used when the caller doesn't inject its own (e.g. plain API
    requests without a LangGraph `context=`). Sources per-task model chains
    from Settings so ops can route each capability to a different model
    without a code change, escalating a task's weight when its input is
    unusually large."""
    settings = get_settings()
    chat_chars = sum(_message_content_len(m) for m in state.messages)
    return RagContext(
        chat_model_chain=settings.model_chain_for(TaskType.CHAT, input_chars=chat_chars),
        memory_model_chain=settings.model_chain_for(TaskType.MEMORY, input_chars=chat_chars),
        chat_tool_names=settings.tools_for(TaskType.CHAT),
        chat_guardrail_names=settings.guardrails_for(TaskType.CHAT),
    )


async def chat(state: RagState, runtime: Runtime[RagContext]) -> dict:
    flow = RagFlow(state, runtime.context or default_context(state))
    replies = await flow.chat_reply()
    # condensed_message_count must be part of the persisted delta, not just set
    # on flow.state: without it the checkpointer never stores the fold cursor,
    # so every turn restores the default 0, re-condenses the whole history, and
    # folds on every turn once the thread is over budget (the tail never resets).
    return {
        "messages": replies,
        "chat_summary": flow.state.chat_summary,
        "condensed_message_count": flow.state.condensed_message_count,
        "total_tokens_used": flow.state.total_tokens_used,
        "context_window": flow.state.context_window,
        "document_ids": flow.state.document_ids,
        "pending_document_id": flow.state.pending_document_id,
        "pending_document_streak": flow.state.pending_document_streak,
    }


graph_builder = StateGraph(RagState, context_schema=RagContext)
graph_builder.add_node("chat", chat)
graph_builder.add_edge(START, "chat")
graph_builder.add_edge("chat", END)

graph = graph_builder.compile()

# `graph_builder` is compiled a second time by the custom FastAPI app
# (`api.app`) with a Postgres-backed checkpointer, so a `thread_id` in the
# invoke config persists conversation state across process restarts for
# `/chat/stream` and follow-up questions. `graph` above stays
# checkpointer-free for the LangGraph Platform/dev server, which supplies
# its own.
