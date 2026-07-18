"""The process-wide compiled chat graph.

Its own module because two things need it and neither can import the other:
`api.app` mounts the routes that *read* a thread's history, while
`api.chat_task` (run by the Hatchet worker) *writes* it — and `api.app`
imports `api.chat_task` to register that task on the worker. A plain global
in `api.app` would make that a cycle.

Both processes must swap the import-time in-memory checkpointer for the
Postgres one via `install_postgres_checkpointer` in their startup lifespans
(`api.app`'s lifespan and `orchestrator.__main__`'s worker lifespan). The
worker is its own process since ADR 0020 (not embedded in uvicorn), so it no
longer inherits the API's swap — without its own call, a turn would
checkpoint into `InMemorySaver` and never reach the table the API serves
history from.

`graph_builder.compile(...)` at import time (rather than `None` until the
lifespan runs) keeps the module importable — and `langgraph.json`'s dev
server usable — without a live Postgres connection, which is the same
reason the builder is compiled twice in the first place.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg_pool import AsyncConnectionPool

from agents.checkpointer import new_checkpoint_pool
from agents.graph import graph_builder

_chat_graph: CompiledStateGraph = graph_builder.compile(checkpointer=InMemorySaver())


def get_chat_graph() -> CompiledStateGraph:
    return _chat_graph


def set_chat_graph(graph: CompiledStateGraph) -> None:
    """Swap the process-wide graph — used to replace the import-time
    in-memory checkpointer with the Postgres-backed one."""
    global _chat_graph
    _chat_graph = graph


async def install_postgres_checkpointer() -> AsyncConnectionPool:
    """Swap the import-time in-memory checkpointer for the Postgres-backed one
    and return the open pool so the caller closes it on shutdown.

    Called from **both** process lifespans: `api.app` (so the API reads a
    `thread_id`'s history from Postgres) and the Hatchet worker
    (`orchestrator.__main__`). The worker is the process that actually *runs*
    a chat turn (ADR 0020 — the V1 SDK runs the worker as its own process, not
    embedded in uvicorn), so without this it would checkpoint into its own
    `InMemorySaver` and nothing would ever reach the `checkpoints` table the
    API serves the sidebar/history from. Must be called on the loop the tasks
    actually run on, so the pool binds to it."""
    pool = new_checkpoint_pool()
    await pool.open()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    set_chat_graph(graph_builder.compile(checkpointer=checkpointer))
    return pool
