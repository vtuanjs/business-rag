"""One chat turn, as a Hatchet task (ADR 0020).

Chat runs through the orchestrator rather than straight off the request so
it gets back-pressure the HTTP path never had: **one turn at a time per
user** (a concurrency key on `user_id` with `max_runs=1`, queued FIFO rather
than rejected — a second turn waits instead of erroring) and a per-user rate
limit. Admin-triggered eval runs share this worker but are deliberately
exempt from both (`evals.tasks`).

Lives in `api/` rather than `agents/` because it needs `api.service`'s
`build_chat_state_and_context`, and `agents` may not import `api`
(`.claude/rules/architecture.md`).

## The input is a path, never bytes

`ChatTaskInput` carries `image_path`, and the task hydrates the image from
`ObjectStore` itself. Passing the built `RagContext` instead would put
`chat_image_block` — a base64 data URI — into Hatchet's Postgres, which is
exactly what ADR 0005 forbids the checkpointer from doing, for the same
reason: task payloads are persisted and would grow linearly with every image
ever sent. The worker is embedded in the API process, so it has the same DI
wiring the request handler does and loses nothing by rebuilding.

It carries `user_id` rather than a `User` for the same reason in miniature:
the queue is durable storage, so it holds the least that works — an id the
task can scope retrieval and experiments with, not a row with an email in it.
"""

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta

from pydantic import BaseModel

from api import service
from api.schemas import ChatRequest
from api.service import SSEEventType
from api.runtime import get_chat_graph
from orchestrator import (
    ConcurrencyExpression,
    ConcurrencyLimitStrategy,
    Context,
    RateLimit,
    RateLimitDuration,
    hatchet,
)
from orchestrator.settings import get_hatchet_settings
from storages.providers import get_experiment_store, get_object_store

logger = logging.getLogger(__name__)

# `ctx.aio_put_stream` — injected so the turn can be run without an engine.
PutStream = Callable[[str], Awaitable[None]]

# A turn is a live model call plus a bounded tool loop; the SDK's 60s default
# would cut off legitimate work on a slow provider or a multi-round tool
# turn.
_EXECUTION_TIMEOUT = timedelta(minutes=10)
# How long a *queued* turn may wait for the user's own in-flight turn to
# finish before the engine gives up on it. This is the visible cost of FIFO
# queueing: with max_runs=1 per user, a burst genuinely waits.
_SCHEDULE_TIMEOUT = timedelta(minutes=10)

# The reply text and per-turn scores/usage already live in the checkpointer
# and `trace_scores`/`llm_usage`; Hatchet's run output is durable storage
# (ADR 0005's payload-bloat rule), so it holds a concise turn summary — enough
# to see what a run did from the dashboard's Overview, not a copy of the reply.
_REPLY_PREVIEW_CHARS = 200


class ChatTaskInput(BaseModel):
    user_id: str
    thread_id: str
    message: str
    # A "/files/<key>" path returned by POST /files — never the image bytes.
    image_path: str | None = None
    # Document ids to scope this turn's search_documents retrieval to (web's
    # "Document" header dropdown). None/empty -> unscoped.
    document_ids: list[str] | None = None


class ChatTaskResult(BaseModel):
    """What a chat turn reports back as its Hatchet run output — a concise
    summary of the turn (visible in the dashboard's Overview), not a copy of
    the reply text (see `_REPLY_PREVIEW_CHARS`)."""

    thread_id: str
    ok: bool
    # Chars streamed to the client — 0 on an error that never produced tokens.
    reply_chars: int
    # First `_REPLY_PREVIEW_CHARS` of the reply, so the Overview shows *what*
    # was said at a glance without persisting the whole answer.
    reply_preview: str
    # The `error` event's payload when the turn failed, else None.
    error: str | None = None


async def run_chat_turn(
    input: ChatTaskInput, put_stream: PutStream, run_id: str | None = None
) -> ChatTaskResult:
    """The turn itself, with the orchestrator's stream as an injected sink.

    Split from the `@hatchet.task` wrapper below so it can be driven without
    an engine — same thin-decorator/logic-in-a-function shape as
    `evals.tasks._score_and_persist`.

    Returns a `ChatTaskResult` summarising the turn; the wrapper hands it back
    as the task's output so it shows in the Hatchet dashboard's Overview.
    """
    object_store = await get_object_store()
    async with get_experiment_store() as experiment_store:
        state, context, applied_variants = await service.build_chat_state_and_context(
            ChatRequest(
                message=input.message,
                thread_id=input.thread_id,
                image_path=input.image_path,
                document_ids=input.document_ids,
            ),
            object_store,
            input.user_id,
            experiment_store,
            input.thread_id,
            run_id,
        )

    reply_parts: list[str] = []
    error: str | None = None
    async for event in service.stream_chat_events(
        get_chat_graph(),
        input.thread_id,
        state,
        context,
        input.user_id,
        applied_variants,
    ):
        event_type = str(event["event"])
        data = event["data"]
        if event_type == SSEEventType.TOKEN:
            reply_parts.append(data)
        elif event_type == SSEEventType.ERROR:
            error = data
        await put_stream(json.dumps({"event": event_type, "data": data}))

    reply = "".join(reply_parts)
    return ChatTaskResult(
        thread_id=input.thread_id,
        ok=error is None,
        reply_chars=len(reply),
        reply_preview=reply[:_REPLY_PREVIEW_CHARS],
        error=error,
    )


@hatchet.task(
    name="chat-turn",
    input_validator=ChatTaskInput,
    # One in-flight turn per user, and queue the rest in order.
    # GROUP_ROUND_ROBIN is the strategy that *waits* — CANCEL_IN_PROGRESS
    # would throw away tokens already paid for, CANCEL_NEWEST would drop the
    # user's message on the floor.
    concurrency=ConcurrencyExpression(
        expression="input.user_id",
        max_runs=1,
        limit_strategy=ConcurrencyLimitStrategy.GROUP_ROUND_ROBIN,
    ),
    rate_limits=[
        RateLimit(
            dynamic_key="input.user_id",
            units=1,
            limit=get_hatchet_settings().hatchet_chat_rate_limit,
            duration=RateLimitDuration.MINUTE,
        )
    ],
    execution_timeout=_EXECUTION_TIMEOUT,
    schedule_timeout=_SCHEDULE_TIMEOUT,
    # A turn that failed has already streamed an `error` event to a client
    # who has moved on; silently re-running it would bill a second call
    # nobody is listening for.
    retries=0,
)
async def chat_turn(input: ChatTaskInput, ctx: Context) -> ChatTaskResult:
    """Run one turn, forwarding each event onto Hatchet's stream for
    `api.app`'s route to re-frame as SSE. The returned `ChatTaskResult`
    becomes the run's Hatchet output (dashboard Overview)."""
    return await run_chat_turn(input, ctx.aio_put_stream, ctx.workflow_run_id)


async def stream_chat_via_orchestrator(thread_id: str, body: ChatRequest, user_id: str):
    """The SSE generator behind `POST /chat/stream`: dispatch this turn to
    the orchestrator and relay its stream back to the client.

    The wire protocol is unchanged from when the route ran the graph inline
    — `thread`/`status`/`token`/`done`/`error`, same payloads — so the
    frontend can't tell the difference.

    Dispatch happens *here*, inside the generator, rather than in the route:
    Hatchet drops stream events published before a consumer attaches, so the
    gap between enqueueing the run and subscribing to it is a window where a
    fast-starting turn could lose its first tokens. Doing both back-to-back
    keeps that window as small as this design allows. It isn't zero, which is
    why the `thread` event is emitted from here (the route already knows the
    id, so it never rides the stream) and why a lost frame costs display text
    only — the reply is checkpointed regardless.
    """
    yield {"event": SSEEventType.THREAD, "data": thread_id}
    # Enforce the per-thread length cap before spending a worker slot: a full
    # thread is refused with a terminal `thread_full` event, never dispatched.
    full = await service.thread_full_event(get_chat_graph(), thread_id)
    if full is not None:
        yield full
        return
    try:
        ref = await chat_turn.aio_run_no_wait(
            ChatTaskInput(
                user_id=str(user_id),
                thread_id=thread_id,
                message=body.message,
                image_path=body.image_path,
                document_ids=body.document_ids,
            )
        )
        async for chunk in hatchet.runs.subscribe_to_stream(ref.workflow_run_id):
            event = json.loads(chunk)
            yield {"event": event["event"], "data": event["data"]}
    except Exception as exc:  # noqa: BLE001 — never let the stream die silently
        # Covers the orchestrator itself failing (engine unreachable, run
        # rejected, stream dropped). A failure *inside* the turn is already
        # reported as an `error` event by `stream_chat_events`.
        logger.exception("chat stream relay failed for thread %s", thread_id)
        yield {"event": SSEEventType.ERROR, "data": f"{type(exc).__name__}: {exc}"}
