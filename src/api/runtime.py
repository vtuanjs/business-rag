"""The process-wide compiled chat graph.

Its own module because two things need it and neither can import the other:
`api.app` builds it (the lifespan swaps the import-time in-memory
checkpointer for the Postgres one) and mounts the routes, while
`api.chat_task` runs it inside the embedded Hatchet worker — and `api.app`
imports `api.chat_task` to register that task on the worker. A plain global
in `api.app` would make that a cycle.

`graph_builder.compile(...)` at import time (rather than `None` until the
lifespan runs) keeps the module importable — and `langgraph.json`'s dev
server usable — without a live Postgres connection, which is the same
reason the builder is compiled twice in the first place.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agents.graph import graph_builder

_chat_graph: CompiledStateGraph = graph_builder.compile(checkpointer=InMemorySaver())


def get_chat_graph() -> CompiledStateGraph:
    return _chat_graph


def set_chat_graph(graph: CompiledStateGraph) -> None:
    """Called once from `api.app`'s lifespan, to swap in the Postgres-backed
    checkpointer so a `thread_id`'s history survives a process restart."""
    global _chat_graph
    _chat_graph = graph
