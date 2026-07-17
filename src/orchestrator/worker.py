"""The Hatchet worker, embedded in the app process rather than run as its
own container (ADR 0020).

Deliberately takes its task list as an argument instead of importing the
task modules itself: that keeps this package free of any business-domain
import, so `orchestrator` stays standalone/extractable like `ai_gateway` and
`storages`. The composition root (`api.app`'s lifespan) is what knows which
tasks exist.

## Why `_aio_start()` and not `start()`

The SDK's public `Worker.start()` is built for a standalone process: it
calls `_setup_loop()`, which raises `LoopAlreadyRunningError` ("This worker
requires its own dedicated event loop") when a loop is already running, then
`run_forever()`s. Neither is usable from inside FastAPI's lifespan.

The obvious workaround — run `start()` on a second thread with its own loop
— is worse *here* specifically, because `storages.postgres.session.get_engine`
is `@lru_cache`d: one asyncpg engine per process, whose connections are
bound to the loop that created them. A worker on a second loop sharing that
cached engine would fail on every DB call it makes. Every task in this repo
touches Postgres, so that isn't a corner case.

`start()` is really just "make a loop, schedule `_aio_start()` on it, run
forever". Scheduling `_aio_start()` on the loop FastAPI already has gets the
intended coroutine with none of the loop management we specifically don't
want, and keeps one loop and one engine per process — the invariant the rest
of the codebase already assumes. The cost is one private API, pinned by a
test that asserts it still exists so an SDK upgrade fails in CI rather than
at runtime.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from orchestrator.client import has_real_token, hatchet

logger = logging.getLogger(__name__)

# Concurrent task slots for the embedded worker. Modest on purpose: this
# worker shares a process (and an event loop) with the API, so slots here
# compete with request handling. Chat is already serialized per user by its
# own concurrency key, so this bounds *cross-user* parallelism plus eval
# fan-out.
_DEFAULT_SLOTS = 10
_WORKER_NAME = "embedded"


@asynccontextmanager
async def embedded_worker(tasks: Sequence[Any]) -> AsyncIterator[None]:
    """Run a Hatchet worker on the caller's event loop for the duration of
    the context. A no-op (with a warning) when no real token is configured,
    so keyless dev and the offline test suite start normally instead of
    spawning a worker that could only fail to authenticate."""
    if not has_real_token():
        logger.warning(
            "HATCHET_CLIENT_TOKEN unset — not starting the embedded worker. "
            "Background jobs and chat turns will fail when dispatched; run "
            "`just hatchet-token` and put the result in .env."
        )
        yield
        return

    worker = hatchet.worker(_WORKER_NAME, slots=_DEFAULT_SLOTS)
    # `start()` would do this for us; `_aio_start()` asserts a non-empty
    # action registry instead of populating it, so register explicitly.
    worker.register_workflows(list(tasks))

    runner = asyncio.create_task(worker._aio_start(), name="hatchet-embedded-worker")
    logger.info("embedded hatchet worker started with %d task(s)", len(tasks))
    try:
        yield
    finally:
        try:
            await worker.exit_gracefully()
        except Exception:  # noqa: BLE001 — shutdown must not mask the real exit path
            logger.exception("embedded hatchet worker shutdown failed")
        runner.cancel()
        # The worker owns long-lived gRPC streams; awaiting the cancellation
        # keeps them from being torn down mid-flight by interpreter exit.
        with contextlib.suppress(asyncio.CancelledError):
            await runner
        logger.info("embedded hatchet worker stopped")
