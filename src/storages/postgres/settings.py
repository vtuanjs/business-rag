"""Where persisted data lives. Separate from `auth.settings.AuthSettings`
(token signing policy) since this package must stay usable by any future
consumer that isn't auth."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Postgres DSN (async driver). Defaults to the docker-compose Postgres
    # started by `just up`. Configurable via env:
    # DATABASE_URL=postgresql+asyncpg://user:pass@host:port/db
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5433/rag"


@lru_cache
def get_storage_settings() -> StorageSettings:
    return StorageSettings()
