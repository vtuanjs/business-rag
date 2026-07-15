"""Business logic behind the FastAPI routes in `api/app.py`.

Route functions in `app.py` are kept to Depends-wiring + a call into this
module — request validation, graph invocation, response shaping, and the SSE
event protocol all live here so they can be read/tested independently of
FastAPI's routing decorators.
"""

import json
import logging
import re
from enum import StrEnum

from fastapi import HTTPException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from agents.context import TutorContext
from agents.flows.tutor_flow import NEED_VERIFIED_KEY
from agents.graph import default_context
from agents.state import RoutingCommand, TutorState
from ai_gateway import GatewayError, image_content_block
from api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatThreadDetail,
    ChatThreadPage,
    ChatThreadSummary,
    QuestionRequest,
)
from observability.otel import open_session, trace_callbacks
from modules.hint import HintOutput
from modules.solution import SolutionOutput
from middlewares import request_id_var, thread_id_var, user_id_var
from pkg.utils import uuid7
from api.platform import FILES_PATH_PREFIX
from storages import ChatThreadOwner, ChatThreadStore, ObjectStore, User
from storages.postgres.models import TraceSessionKind

logger = logging.getLogger(__name__)


class SSEEventType(StrEnum):
    """The `chat_stream` SSE wire protocol's `event` values (see
    `stream_chat_events`'s docstring) — the frontend switches on these, so
    they're a fixed vocabulary."""

    THREAD = "thread"
    STATUS = "status"
    TOKEN = "token"
    DONE = "done"
    ERROR = "error"


# Splits a reply into word-sized, whitespace-preserving chunks for SSE
# streaming (the reply itself is generated in one shot, not token-by-token —
# see stream_chat_events's docstring).
_CHUNK_RE = re.compile(r"\S+\s*")

# Sidebar thread titles are derived from the first user message; keep them
# short enough to fit a single line in the list.
_THREAD_TITLE_MAX_LEN = 60

# Default page sizes for the sidebar thread list and a thread's message
# history — both support scroll-driven lazy loading on the web client (see
# ChatThreadPage/ChatThreadDetail.has_more).
DEFAULT_THREAD_LIST_LIMIT = 20
DEFAULT_MESSAGE_PAGE_LIMIT = 30


def object_key_from_path(path: str) -> str:
    if not path.startswith(FILES_PATH_PREFIX):
        raise HTTPException(status_code=400, detail=f"Invalid file path {path!r}")
    return path.removeprefix(FILES_PATH_PREFIX)


async def hydrate_image_url(image_path: str | None, object_store: ObjectStore) -> str | None:
    """Fetch an uploaded image and return it as a `data:` URI, for the
    checkpointer-free hint/solution flows only — safe to hydrate eagerly
    since that state is never persisted (unlike chat, see stream_chat_events)."""
    if not image_path:
        return None
    data, content_type = await object_store.get(object_key_from_path(image_path))
    return image_content_block(data, content_type)["image_url"]["url"]


def message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


async def require_owned_thread(
    thread_id: str, current_user: User, chat_thread_store: ChatThreadStore
) -> ChatThreadOwner:
    """The caller's owner row for `thread_id`, or 404 if it doesn't exist or
    belongs to someone else — the existence-hiding rule (404, never 403, so
    ownership can't leak thread existence) shared by every per-thread route."""
    owner = await chat_thread_store.get_owner(thread_id)
    if owner is None or owner.user_id != current_user.id:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
    return owner


async def invoke_graph(
    graph: CompiledStateGraph,
    state: TutorState,
    *,
    user_id: int,
    context: TutorContext | None = None,
) -> dict:
    session_kind = TraceSessionKind[state.routing_command.name]
    try:
        async with open_session(session_kind, user_id=user_id, request_id=request_id_var.get()):
            return await graph.ainvoke(
                state, context=context, config={"callbacks": trace_callbacks()}
            )
    except GatewayError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def get_hints(
    body: QuestionRequest,
    graph: CompiledStateGraph,
    current_user: User,
    object_store: ObjectStore,
) -> HintOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(
        routing_command=RoutingCommand.HINT,
        question=body.question,
        student_attempt=body.student_attempt,
        question_image_url=await hydrate_image_url(body.image_path, object_store),
    )
    context = default_context(state).model_copy(update={"grade": body.grade, "school": body.school})
    result = await invoke_graph(graph, state, user_id=current_user.id, context=context)
    return result["hints"]


async def get_solution(
    body: QuestionRequest,
    graph: CompiledStateGraph,
    current_user: User,
    object_store: ObjectStore,
) -> SolutionOutput:
    user_id_var.set(str(current_user.id))
    state = TutorState(
        routing_command=RoutingCommand.SOLUTION,
        question=body.question,
        question_image_url=await hydrate_image_url(body.image_path, object_store),
    )
    context = default_context(state).model_copy(update={"grade": body.grade, "school": body.school})
    result = await invoke_graph(graph, state, user_id=current_user.id, context=context)
    return result["solution"]


async def resolve_chat_thread_id(
    body: ChatRequest, current_user: User, chat_thread_store: ChatThreadStore
) -> str:
    if body.thread_id:
        thread_id = body.thread_id
        owner = await chat_thread_store.get_owner(thread_id)
        if owner is not None and owner.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Thread does not belong to this user")
        if owner is None:
            await chat_thread_store.create_owner(thread_id=thread_id, user_id=current_user.id)
    else:
        thread_id = uuid7()
        await chat_thread_store.create_owner(thread_id=thread_id, user_id=current_user.id)
    return thread_id


async def set_chat_thread_pinned(
    thread_id: str, current_user: User, chat_thread_store: ChatThreadStore, *, pinned: bool
) -> None:
    await require_owned_thread(thread_id, current_user, chat_thread_store)
    await chat_thread_store.set_pinned(thread_id, pinned)


async def rename_chat_thread(
    thread_id: str, current_user: User, chat_thread_store: ChatThreadStore, *, title: str
) -> None:
    await require_owned_thread(thread_id, current_user, chat_thread_store)
    await chat_thread_store.rename(thread_id, title)


async def delete_chat_thread(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    current_user: User,
    chat_thread_store: ChatThreadStore,
) -> None:
    """404s (not 403) for a thread the caller doesn't own, same
    existence-hiding rule as `get_chat_thread`. Removes both the ownership
    row and the thread's checkpointed history — the checkpointer has no
    notion of ownership, so this is the one place that must delete both."""
    await require_owned_thread(thread_id, current_user, chat_thread_store)
    await chat_thread_store.delete_owner(thread_id)
    await chat_graph.checkpointer.adelete_thread(thread_id)


async def build_chat_state_and_context(
    body: ChatRequest, object_store: ObjectStore
) -> tuple[TutorState, TutorContext]:
    message_content = body.message
    if body.image_path:
        # Persisted history only ever gets the path (a few dozen bytes) —
        # never the base64 bytes, which would bloat the checkpointer table
        # linearly with every image ever sent in this thread. The actual
        # image is hydrated below and passed via `context` (never
        # checkpointed) so TutorFlow can attach it for this call only.
        message_content = f"{body.message}\n\n![attached image]({body.image_path})"
    state = TutorState(
        routing_command=RoutingCommand.CHAT, messages=[HumanMessage(content=message_content)]
    )
    context = default_context(state).model_copy(update={"grade": body.grade, "school": body.school})
    if body.image_path:
        data, content_type = await object_store.get(object_key_from_path(body.image_path))
        context = context.model_copy(
            update={"chat_image_block": image_content_block(data, content_type)}
        )
    return state, context


async def stream_chat_events(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    state: TutorState,
    context: TutorContext,
    current_user: User,
):
    """Stream a chat reply over SSE.

    Runs the full `chat` graph node (history, guardrails, memory, tool loop)
    keyed on `thread_id` — the client passes back the id from the first
    reply's "thread" event so follow-up turns see prior messages via the
    graph's checkpointer. When the turn needs a tool, the reply is generated
    in one call then chunked for the client rather than streamed
    token-by-token, since the tool loop needs a complete response to decide
    whether to call a tool; when it doesn't, `TutorFlow.chat_reply` streams
    the model's real tokens via `emit_token`, relayed here directly. Either
    way, progress through the call (routing, delegating to a
    sub-agent, calling a tool, answering) is streamed live as "status"
    events via the flow's `emit_status` (`status`) — both ride the
    same LangGraph custom stream channel, distinguished by payload shape.
    """
    thread_id_var.set(thread_id)
    config = {"configurable": {"thread_id": thread_id}, "callbacks": trace_callbacks()}

    logger.debug("stream_chat_events: emitting thread event thread_id=%s", thread_id)
    yield {"event": SSEEventType.THREAD, "data": thread_id}
    final_messages: list[BaseMessage] | None = None
    streamed_tokens = False
    try:
        # One trace_sessions row per turn (not per thread — unlike Langfuse's
        # propagate_attributes(session_id=...), a session here is "one graph
        # invocation," matching invoke_graph's hint/solution sessions; the
        # thread_id column is what still groups every turn's session under
        # one conversation for the /admin sessions view).
        async with open_session(
            TraceSessionKind.CHAT,
            user_id=current_user.id,
            thread_id=thread_id,
            request_id=request_id_var.get(),
        ):
            async for mode, payload in chat_graph.astream(
                state, config, context=context, stream_mode=["custom", "updates"]
            ):
                if mode == "custom":
                    if "token" in payload:
                        streamed_tokens = True
                        yield {"event": SSEEventType.TOKEN, "data": payload["token"]}
                    else:
                        yield {"event": SSEEventType.STATUS, "data": json.dumps(payload)}
                else:
                    for node_update in payload.values():
                        if "messages" in node_update:
                            final_messages = node_update["messages"]
    except GatewayError as exc:
        logger.debug("stream_chat_events: emitting error event: %s", exc)
        yield {"event": SSEEventType.ERROR, "data": str(exc)}
        return
    except Exception as exc:  # noqa: BLE001 — never let the stream die silently
        logger.exception("stream_chat_events: unexpected error")
        yield {"event": SSEEventType.ERROR, "data": f"{type(exc).__name__}: {exc}"}
        return
    reply = final_messages[-1] if final_messages else AIMessage(content="")
    if not streamed_tokens:
        content = message_text(reply)
        for chunk in _CHUNK_RE.findall(content):
            yield {"event": SSEEventType.TOKEN, "data": chunk}
    need_verified = bool(reply.additional_kwargs.get(NEED_VERIFIED_KEY))
    logger.debug("stream_chat_events: emitting done event need_verified=%s", need_verified)
    yield {"event": SSEEventType.DONE, "data": json.dumps({"need_verified": need_verified})}


async def list_chat_threads(
    chat_graph: CompiledStateGraph,
    current_user: User,
    chat_thread_store: ChatThreadStore,
    *,
    limit: int = DEFAULT_THREAD_LIST_LIMIT,
    offset: int = 0,
) -> ChatThreadPage:
    """Sidebar listing: one entry per chat thread that belongs to the
    caller — pinned threads first, then newest-created first — titled from
    the first user message. `limit`/`offset` are pushed down as a real
    `ORDER BY pinned_at DESC NULLS LAST, created_at DESC LIMIT OFFSET` SQL
    query (`ChatThreadStore.list_owners_for_user`) — only the requested
    page's owner rows are fetched from Postgres, and only that page's
    checkpoints are read to build a title, so lazy-loading the sidebar
    doesn't cost more than the page it renders."""
    user_id_var.set(str(current_user.id))
    owners, has_more = await chat_thread_store.list_owners_for_user(
        current_user.id, limit=limit, offset=offset
    )

    threads = []
    for owner in owners:
        snapshot = await chat_graph.aget_state({"configurable": {"thread_id": owner.thread_id}})
        messages = snapshot.values.get("messages", [])
        first_user_message = next((m for m in messages if isinstance(m, HumanMessage)), None)
        if first_user_message is None and owner.custom_title is None:
            continue
        title = owner.custom_title or message_text(first_user_message)[:_THREAD_TITLE_MAX_LEN]
        threads.append(
            ChatThreadSummary(
                thread_id=owner.thread_id,
                title=title,
                created_at=owner.created_at.isoformat(),
                pinned=owner.pinned_at is not None,
            )
        )
    return ChatThreadPage(threads=threads, has_more=has_more)


async def get_chat_thread(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    current_user: User,
    chat_thread_store: ChatThreadStore,
    *,
    limit: int = DEFAULT_MESSAGE_PAGE_LIMIT,
    before: int | None = None,
) -> ChatThreadDetail:
    """A page of message history for a thread, so the client can restore it
    and continue the conversation. 404s (not 403) for a thread the caller
    doesn't own, so ownership doesn't leak thread existence.

    The checkpointer only ever returns the full message list in one shot —
    there's no partial-retrieval query underneath — so pagination is a slice
    taken after that single fetch. It still pays off: it caps response
    payload size and DOM node count on a long-running thread. `before`
    (an index into the full chronological list) selects the page ending
    just before it, defaulting to the most recent `limit` messages; the
    response's `next_before` is the index to pass on the next call to walk
    further back, scroll-up lazy-load style, until `has_more` is False."""
    await require_owned_thread(thread_id, current_user, chat_thread_store)
    user_id_var.set(str(current_user.id))
    thread_id_var.set(thread_id)
    snapshot = await chat_graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = [
        ChatMessage(
            role="user" if isinstance(m, HumanMessage) else "assistant",
            content=text,
            need_verified=bool(m.additional_kwargs.get(NEED_VERIFIED_KEY)),
        )
        for m in snapshot.values.get("messages", [])
        if isinstance(m, (HumanMessage, AIMessage)) and (text := message_text(m))
    ]
    if not messages:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
    end = len(messages) if before is None else max(0, min(before, len(messages)))
    start = max(0, end - limit)
    has_more = start > 0
    return ChatThreadDetail(
        thread_id=thread_id,
        messages=messages[start:end],
        has_more=has_more,
        next_before=start if has_more else None,
    )
