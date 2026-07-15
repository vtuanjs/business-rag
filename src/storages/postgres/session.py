"""Async SQLAlchemy engine/session for Postgres-backed storage."""

from collections.abc import AsyncGenerator
from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.postgres.settings import get_storage_settings


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(get_storage_settings().database_url)


def new_session_factory() -> async_sessionmaker[AsyncSession]:
    """The one place that configures how sessions are opened
    (`expire_on_commit=False` so returned ORM objects stay usable after the
    `async with` block). Reused by every caller that opens its own session
    outside a FastAPI request (`storages.providers`, `store.py`)."""
    return async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with new_session_factory()() as session:
        yield session
