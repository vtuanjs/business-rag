"""The tutor graph: a command router with one leaf node per capability.

The client calls the same thread repeatedly with different commands ("give me
hints", then later "show the solution"); LangGraph checkpointing keeps the
thread state between calls. Each node is a leaf — one capability per
invocation.

    START --routing_by_command--> chat | generate_hints | generate_solution --> END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agents.context import TutorContext
from agents.flows.tutor_flow import TutorFlow
from agents.state import RoutingCommand, TutorState
from settings import get_settings
from task_type import TaskType


def routing_by_command(state: TutorState) -> str:
    return state.routing_command.value


def _message_content_len(message: object) -> int:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return len(content) if isinstance(content, str) else 0


def default_context(state: TutorState) -> TutorContext:
    """Context used when the caller doesn't inject its own (e.g. plain API
    requests without a LangGraph `context=`). Sources per-task model chains
    from Settings so ops can route each capability to a different model
    without a code change, escalating a task's weight when its input is
    unusually large."""
    settings = get_settings()
    question_chars = len(state.question or "")
    chat_chars = sum(_message_content_len(m) for m in state.messages)
    return TutorContext(
        chat_model_chain=settings.model_chain_for(TaskType.CHAT, input_chars=chat_chars),
        hint_model_chain=settings.model_chain_for(TaskType.HINT, input_chars=question_chars),
        solution_model_chain=settings.model_chain_for(
            TaskType.SOLUTION, input_chars=question_chars
        ),
        memory_model_chain=settings.model_chain_for(TaskType.MEMORY, input_chars=chat_chars),
        chat_tool_names=settings.tools_for(TaskType.CHAT),
        hint_tool_names=settings.tools_for(TaskType.HINT),
        solution_tool_names=settings.tools_for(TaskType.SOLUTION),
        chat_guardrail_names=settings.guardrails_for(TaskType.CHAT),
        hint_guardrail_names=settings.guardrails_for(TaskType.HINT),
        solution_guardrail_names=settings.guardrails_for(TaskType.SOLUTION),
    )


async def chat(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or default_context(state))
    replies = await flow.chat_reply()
    return {"messages": replies, "chat_summary": flow.state.chat_summary}


async def generate_hints(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or default_context(state))
    return {"hints": await flow.generate_hints()}


async def generate_solution(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or default_context(state))
    return {"solution": await flow.generate_solution()}


graph_builder = StateGraph(TutorState, context_schema=TutorContext)
graph_builder.add_node("chat", chat)
graph_builder.add_node("generate_hints", generate_hints)
graph_builder.add_node("generate_solution", generate_solution)

graph_builder.add_conditional_edges(
    START,
    routing_by_command,
    {
        RoutingCommand.CHAT.value: "chat",
        RoutingCommand.HINT.value: "generate_hints",
        RoutingCommand.SOLUTION.value: "generate_solution",
    },
)
graph_builder.add_edge("chat", END)
graph_builder.add_edge("generate_hints", END)
graph_builder.add_edge("generate_solution", END)

graph = graph_builder.compile()

# `graph_builder` is compiled a second time by the custom FastAPI app
# (`api.app`) with a Postgres-backed checkpointer, so a `thread_id`
# in the invoke config persists conversation state (e.g. `messages`) across
# process restarts for `/tutor/chat/stream` and follow-up questions. `graph`
# above stays checkpointer-free for the stateless hints/solution endpoints
# and for the LangGraph Platform/dev server, which supplies its own.
