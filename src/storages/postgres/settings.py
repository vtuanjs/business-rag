"""Where persisted data lives. Separate from `auth.settings.AuthSettings`
(token signing policy) since this package must stay usable by any future
consumer that isn't auth."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Postgres DSN (async driver). REQUIRED — no default on purpose: a
    # localhost fallback would let a server that forgot DATABASE_URL start up
    # pointing at the wrong (or no) database instead of failing loudly.
    # DATABASE_URL=postgresql+asyncpg://user:pass@host:port/db
    database_url: str = Field(min_length=1)


@lru_cache
def get_storage_settings() -> StorageSettings:
    return StorageSettings()
