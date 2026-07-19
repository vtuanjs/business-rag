"""Business logic behind the FastAPI routes in `api/app.py`.

Route functions in `app.py` are kept to Depends-wiring + a call into this
module — request validation, graph invocation, response shaping, and the SSE
event protocol all live here so they can be read/tested independently of
FastAPI's routing decorators.
"""

import asyncio
import json
import logging
import re
from enum import StrEnum

from fastapi import HTTPException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from agents.checkpointer import RETRIABLE_CHECKPOINT_ERRORS
from agents.context import RagContext, attach_image_stub
from agents.graph import default_context
from agents.state import RagState
from ai_gateway import GatewayError, image_content_block
from experiments import (
    AppliedVariant,
    EXPERIMENT_SCORE_NAME,
    apply_overrides,
    assign_running_experiments,
    experiment_score_value,
)
from api.schemas import (
    ChatMessage,
    ChatMessageFeedbackResponse,
    ChatRequest,
    ChatThreadDetail,
    ChatThreadPage,
    ChatThreadSummary,
)
from observability.otel import open_session, score_current_trace, trace_callbacks
from middlewares import request_id_var, thread_id_var, user_id_var
from pkg.utils import exponential_backoff_delay, object_key_from_file_path, uuid7
from storages import (
    ChatFeedbackStore,
    ChatThreadOwner,
    ChatThreadStore,
    ExperimentStore,
    ObjectStore,
    User,
)
from storages.postgres.models import (
    AUTHENTICATED_ROLE_PRINCIPAL_ID,
    DocumentAclPrincipalType,
    FeedbackRating,
    TraceSessionKind,
)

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

# Re-runs of a turn whose checkpoint I/O died before any token reached the
# client (a connection the server closed mid-query, or Postgres briefly
# unreachable). The common case is a stale pooled connection: the first
# `aget_tuple` fails at loop entry *before* the model runs, so that retry is
# free, and the pool hands a fresh connection on the next attempt — two gives
# it a second healthy checkout. More than this buys little: a genuinely down
# database won't recover inside a turn, and a retry after the graph has begun
# executing re-runs the model.
_MAX_CHECKPOINT_RETRIES = 2

# Wait before re-running a turn whose checkpoint I/O died. Immediate retries
# blow through the window a bouncing Postgres ("server terminated abnormally")
# or a re-establishing NAT mapping needs to come back — both re-attempts fire
# in milliseconds and fail before a fresh connection is possible. A short
# backoff (0.25s, then 0.5s) lets that window pass while staying inside a
# turn's latency budget.
_CHECKPOINT_RETRY_BASE_SECONDS = 0.25

# Default page sizes for the sidebar thread list and a thread's message
# history — both support scroll-driven lazy loading on the web client (see
# ChatThreadPage/ChatThreadDetail.has_more).
DEFAULT_THREAD_LIST_LIMIT = 20
DEFAULT_MESSAGE_PAGE_LIMIT = 30


def object_key_from_path(path: str) -> str:
    key = object_key_from_file_path(path)
    if key is None:
        raise HTTPException(status_code=400, detail=f"Invalid file path {path!r}")
    return key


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


async def submit_chat_message_feedback(
    thread_id: str,
    message_index: int,
    current_user: User,
    chat_thread_store: ChatThreadStore,
    chat_feedback_store: ChatFeedbackStore,
    *,
    rating: FeedbackRating,
    comment: str | None,
) -> ChatMessageFeedbackResponse:
    """Thumbs feedback on one message of a thread, keyed on the same
    `(thread_id, message_index)` a client already uses to address a message
    from `GET /chat/threads/{id}`'s paginated history — there is no other
    per-message id in this repo (messages live opaquely inside LangGraph's
    checkpointer). 404s (not 403) for a thread the caller doesn't own, same
    existence-hiding rule as every other per-thread route. A resubmission
    for the same `(thread_id, message_index)` by the same user updates the
    existing row in place rather than creating a duplicate."""
    await require_owned_thread(thread_id, current_user, chat_thread_store)
    feedback = await chat_feedback_store.upsert_feedback(
        thread_id=thread_id,
        message_index=message_index,
        rating=rating,
        comment=comment,
        created_by=current_user.id,
    )
    return ChatMessageFeedbackResponse(
        id=feedback.id,
        thread_id=feedback.thread_id,
        message_index=feedback.message_index,
        rating=feedback.rating,
        comment=feedback.comment,
        created_at=feedback.created_at,
    )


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
    body: ChatRequest,
    object_store: ObjectStore,
    user_id: str,
    experiment_store: ExperimentStore,
    thread_id: str,
) -> tuple[RagState, RagContext, list[AppliedVariant]]:
    """Build this turn's graph input. Takes a bare `user_id` rather than a
    `User` because it only ever needed the id, and its caller is now the
    chat task (`api.chat_task`), whose input deliberately carries no more of
    the caller than that."""
    message_content = body.message
    if body.image_path:
        # Persisted history only ever gets the path (a few dozen bytes) —
        # never the base64 bytes, which would bloat the checkpointer table
        # linearly with every image ever sent in this thread. The actual
        # image is hydrated below and passed via `context` (never
        # checkpointed) so RagFlow can attach it for this call only; RagFlow
        # strips this stub back out of the model-facing text (see
        # `agents.context.strip_attached_image_stub`).
        message_content = attach_image_stub(body.message, body.image_path)
    state = RagState(messages=[HumanMessage(content=message_content)])
    context = default_context(state)
    # search_documents's ACL scope for this turn: the caller themselves plus
    # the "every authenticated user" role every document is granted by
    # default (`ingestion.jobs.ensure_document_container`) — so retrieval
    # stays open by default and only narrows for a document an admin has
    # explicitly restricted.
    context = context.model_copy(
        update={
            "principal_ids": [
                (DocumentAclPrincipalType.USER, str(user_id)),
                (DocumentAclPrincipalType.ROLE, AUTHENTICATED_ROLE_PRINCIPAL_ID),
            ]
        }
    )
    if body.image_path:
        data, content_type = await object_store.get(object_key_from_path(body.image_path))
        context = context.model_copy(
            update={"chat_image_block": image_content_block(data, content_type)}
        )
    # A/B & canary: layer any running experiment's variant overrides onto the
    # context, and return the assignments so the turn's trace session can be
    # tagged with each variant (the join key results/canary analysis uses).
    # Best-effort inside `experiments` — never breaks a chat turn.
    assignments = await assign_running_experiments(
        experiment_store, user_id=user_id, thread_id=thread_id
    )
    context = apply_overrides(context, [variant for variant, _ in assignments])
    applied = [applied for _, applied in assignments]
    return state, context, applied


async def stream_chat_events(
    chat_graph: CompiledStateGraph,
    thread_id: str,
    state: RagState,
    context: RagContext,
    user_id: str,
    applied_variants: list[AppliedVariant] | None = None,
):
    """Generate one chat turn's events.

    Runs the full `chat` graph node (history, guardrails, memory, tool loop)
    keyed on `thread_id` — the client passes back the id from the first
    reply's "thread" event so follow-up turns see prior messages via the
    graph's checkpointer. When the turn needs a tool, the reply is generated
    in one call then chunked for the client rather than streamed
    token-by-token, since the tool loop needs a complete response to decide
    whether to call a tool; when it doesn't, `RagFlow.chat_reply` streams the
    model's real tokens via `emit_token`, relayed here directly. Either way,
    progress through the call (routing, calling a tool, answering) is
    streamed live as "status" events via the flow's `emit_status` — both
    ride the same LangGraph custom stream channel, distinguished by payload
    shape.

    Yields the same `{"event", "data"}` shape sse-starlette wants, but no
    longer goes straight to the client: this runs inside the chat task
    (`api.chat_task`) on the Hatchet worker, which forwards each event over
    Hatchet's stream for `api.app`'s route to re-frame as SSE. The `thread`
    event is deliberately *not* emitted here — the route already knows the
    thread id and sends it before subscribing, so it can't be lost to
    Hatchet's "events published before a consumer attaches are dropped" rule.
    """
    thread_id_var.set(thread_id)
    config = {"configurable": {"thread_id": thread_id}, "callbacks": trace_callbacks()}

    final_messages: list[BaseMessage] | None = None
    total_tokens_used: int | None = None
    context_window: int | None = None
    streamed_tokens = False
    try:
        # One trace_sessions row per turn (not per thread) — the thread_id
        # column is what still groups every turn's session under one
        # conversation for the /admin sessions view.
        async with open_session(
            TraceSessionKind.CHAT,
            # `user_id` arrives as a str (the chat task's input carries it that
            # way, ADR 0020), but `TraceSession.user_id` is an int column.
            user_id=int(user_id),
            thread_id=thread_id,
            request_id=request_id_var.get(),
        ):
            # Tag this turn's session with each experiment variant it was
            # assigned, so results/canary analysis can find it later.
            for applied in applied_variants or []:
                score_current_trace(
                    name=EXPERIMENT_SCORE_NAME,
                    value=experiment_score_value(applied.experiment_id, applied.variant_key),
                    data_type="CATEGORICAL",
                    comment=applied.experiment_name,
                )
            # Retry a turn whose checkpoint I/O drops before any token has
            # reached the client — re-running is safe (checkpoint writes are
            # idempotent per (thread_id, checkpoint_id)) precisely while
            # `streamed_tokens` is False; once tokens have gone out, a re-run
            # would double them, so we let the error surface instead.
            attempt = 0
            while True:
                try:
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
                                if "total_tokens_used" in node_update:
                                    total_tokens_used = node_update["total_tokens_used"]
                                if "context_window" in node_update:
                                    context_window = node_update["context_window"]
                    break
                except RETRIABLE_CHECKPOINT_ERRORS as exc:
                    if streamed_tokens or attempt >= _MAX_CHECKPOINT_RETRIES:
                        raise
                    delay = exponential_backoff_delay(_CHECKPOINT_RETRY_BASE_SECONDS, attempt)
                    attempt += 1
                    final_messages = None
                    total_tokens_used = None
                    context_window = None
                    logger.warning(
                        "checkpoint connection lost before any token (attempt %d/%d), "
                        "retrying turn for thread %s in %.2fs: %s",
                        attempt,
                        _MAX_CHECKPOINT_RETRIES,
                        thread_id,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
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
    logger.debug("stream_chat_events: emitting done event")
    # `context_window` is only ever set once a model has actually answered on
    # this thread (RagFlow._finalize_usage) — omitted (not zero) until then,
    # so the client can tell "no data yet" apart from "0-token window".
    done_payload: dict = {}
    if context_window is not None:
        done_payload["context_usage"] = {
            "used": total_tokens_used or 0,
            "total": context_window,
        }
    yield {"event": SSEEventType.DONE, "data": json.dumps(done_payload)}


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
        ChatMessage(role="user" if isinstance(m, HumanMessage) else "assistant", content=text)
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
