"""Async SQLAlchemy engine/session for Postgres-backed storage."""

import asyncio
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.postgres.settings import get_storage_settings

# One engine per event loop, not one per process. An asyncpg connection is
# bound to the loop that created it, and this process runs more than one loop:
# the FastAPI/uvicorn request loop, and — in the Hatchet worker
# (`python -m orchestrator`, ADR 0020) — the worker's task loop plus its
# lifespan loop. A single cached engine shared across them raises
# "got Future attached to a different loop" (or, for best-effort writes like
# tracing, fails silently). Keying by the running loop's id gives each loop
# its own engine; in a process with one persistent loop that's just one
# engine, same as before.
_engines: dict[int, AsyncEngine] = {}


def get_engine() -> AsyncEngine:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        # No running loop (e.g. a sync bootstrap path) — a single shared
        # engine under a sentinel key is fine; the multi-loop concern only
        # arises for connections opened from within a loop.
        loop_id = 0
    engine = _engines.get(loop_id)
    if engine is None:
        # pool_pre_ping validates a pooled connection before use, replacing one
        # the server has since closed (idle timeout, Postgres restart, network
        # blip) instead of failing the query on a dead connection — the asyncpg
        # analogue of the psycopg pool's `check` in agents.checkpointer.
        engine = create_async_engine(get_storage_settings().database_url, pool_pre_ping=True)
        _engines[loop_id] = engine
    return engine


def new_session_factory() -> async_sessionmaker[AsyncSession]:
    """The one place that configures how sessions are opened
    (`expire_on_commit=False` so returned ORM objects stay usable after the
    `async with` block). Reused by every caller that opens its own session
    outside a FastAPI request (`storages.providers`, `store.py`)."""
    return async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with new_session_factory()() as session:
        yield session
