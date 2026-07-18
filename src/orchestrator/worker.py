"""Build and run the Hatchet worker (ADR 0020).

The worker runs as its **own process** (`python -m orchestrator`), not
embedded in the uvicorn event loop. That is the only shape the V1 SDK
supports: `Worker.start()` owns its loop and spawns the action listener as a
subprocess (`docs.hatchet.run/v1/workers` — "workers as separate, dedicated
processes rather than embedded within web servers"). Trying to run it inside
uvicorn fails — the listener's `multiprocessing` spawn re-imports `__main__`
and crashes. As its own process, `__main__` is the guarded `orchestrator`
entry point, so spawn re-imports it safely.

`run_worker` takes its task list as an argument rather than importing the
task modules, so this module stays free of any business-domain import and
`orchestrator` remains standalone/extractable. `orchestrator.__main__` is the
composition root that assembles the list (it's allowed to import the task
modules, the same way `api.app` is)."""

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any

from orchestrator.client import has_real_token, hatchet

logger = logging.getLogger(__name__)

# Concurrent task slots. Chat is already serialized per user by its own
# concurrency key, so this bounds cross-user parallelism plus eval fan-out
# on the one worker process.
_DEFAULT_SLOTS = 10
_WORKER_NAME = "business-rag"

# An async generator run once, on the worker's *own* event loop, before it
# serves tasks. This is where DB-touching startup must go: the process-cached
# asyncpg engine (`storages.postgres.session.get_engine`) binds to whatever
# loop first uses it, and tasks run on the worker's loop — so priming it from
# any other loop (e.g. an `asyncio.run(...)` in `__main__`) would leave every
# task's query "attached to a different loop".
Lifespan = Callable[[], AsyncGenerator[Any, Any]]


def run_worker(tasks: Sequence[Any], *, lifespan: Lifespan | None = None) -> None:
    """Register `tasks` and block, executing them, until the process is
    signalled to stop. Refuses to start without a real token — a keyless
    process could only fail to authenticate in a retry loop."""
    if not has_real_token():
        raise RuntimeError(
            "HATCHET_CLIENT_TOKEN is not set — cannot start the worker. "
            "Run `just hatchet-token` and put the result in .env."
        )
    worker = hatchet.worker(
        _WORKER_NAME, slots=_DEFAULT_SLOTS, workflows=list(tasks), lifespan=lifespan
    )
    logger.info("starting hatchet worker with %d task(s)", len(tasks))
    worker.start()
