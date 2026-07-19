"""A Postgres-checkpointed compilation of the chat graph, for callers outside
the FastAPI request lifecycle.

`api.app` compiles the graph with a Postgres checkpointer inside its
`lifespan` and keeps it for the server's lifetime. A background job (e.g.
`feedback.harvest`, which needs to read a thread's message history) has no
such long-lived graph, so it opens its own short-lived one here — the same
pool/`AsyncPostgresSaver`/compile recipe, wrapped in an async context manager
so the connection pool is always closed.

`thread_history` renders a thread's checkpointed messages into the same
`(role, text)` shape `GET /chat/threads/{id}` produces, so a caller can pair
a `message_index` back to its text.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from agents.graph import graph_builder
from agents.memory import dedupe_replayed_turns
from settings import get_settings

logger = logging.getLogger(__name__)

# Checkpoint-write failures worth one re-run: a connection the server closed
# *while the query was in flight* (`OperationalError` — `check`/pool_pre_ping
# can't catch this, they only validate at checkout) and Postgres being briefly
# unreachable (`PoolTimeout`, e.g. mid-restart). A caller retries only when the
# turn produced no client-visible output yet, since the checkpoint write is
# idempotent per (thread_id, checkpoint_id) but re-streaming tokens is not.
RETRIABLE_CHECKPOINT_ERRORS: tuple[type[Exception], ...] = (psycopg.OperationalError, PoolTimeout)


def new_checkpoint_pool() -> AsyncConnectionPool:
    """The one connection-pool recipe every Postgres-checkpointed compilation
    of the chat graph uses — shared by the process-lifetime graph (`api.app`'s
    and the Hatchet worker's lifespans, via `api.runtime`) and the short-lived
    per-job graph (`open_checkpointed_graph`). Returned unopened; the caller
    owns `open()`/`close()` because those lifetimes differ."""
    return AsyncConnectionPool(
        conninfo=get_settings().checkpoint_database_url,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0,
            # TCP keepalives on every checkpoint connection. The pool keeps
            # `min_size` connections alive for the process lifetime, so between
            # a chat turn and its follow-up they sit idle — long enough for a
            # NAT (Colima's VM networking locally, any firewall in prod) to
            # silently drop the mapping into a half-open socket the checkout
            # `check` can't reliably catch. The next `aget_tuple` then dies
            # mid-read with "server closed the connection unexpectedly".
            # Keepalives force periodic traffic that preserves the mapping and
            # surfaces a genuinely dead peer within ~30-80s instead.
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
        # Validate (and transparently replace) a pooled connection before
        # handing it out. Without this the pool serves connections the server
        # has since closed — an idle-timeout, a Postgres restart, a network
        # blip — and the next checkpoint write dies with "consuming input
        # failed: server closed the connection unexpectedly". The check makes a
        # stale connection cost one silent reconnect instead of a failed turn.
        check=AsyncConnectionPool.check_connection,
        open=False,
    )


@asynccontextmanager
async def open_checkpointed_graph() -> AsyncIterator[CompiledStateGraph]:
    """Compile the chat graph against a Postgres checkpointer for the lifetime
    of the `async with` block. Same recipe as `api.app`'s lifespan, factored
    out so a background job can reuse it without duplicating the pool setup."""
    pool = new_checkpoint_pool()
    await pool.open()
    try:
        checkpointer = AsyncPostgresSaver(pool)
        yield graph_builder.compile(checkpointer=checkpointer)
    finally:
        await pool.close()


async def thread_history(graph: CompiledStateGraph, thread_id: str) -> list[tuple[str, str]]:
    """A thread's checkpointed messages as `(role, text)` pairs, chronological
    — the resolver shape `feedback.harvest` consumes. Empty when the thread
    has no state yet."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    history: list[tuple[str, str]] = []
    # Dedup an adjacent replayed turn identically to `GET /chat/threads/{id}`
    # (`api.service.get_thread_messages`) so a stored `message_index` resolves
    # to the same message the client addressed. See `dedupe_replayed_turns`.
    for message in dedupe_replayed_turns(snapshot.values.get("messages", [])):
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        content = message.content
        text = content if isinstance(content, str) else str(content)
        if text:
            history.append((role, text))
    return history
