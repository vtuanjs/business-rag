import asyncio
import re
from datetime import datetime
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config
from sqlmodel import SQLModel

from storages.postgres import models as storage_models  # noqa: F401 — registers tables on SQLModel.metadata
from storages.postgres.settings import get_storage_settings
from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = SQLModel.metadata


# Tables LangGraph's AsyncPostgresSaver.setup() creates/owns for its own
# checkpointing (see `lifespan` in api/app.py) — not modeled in
# SQLModel.metadata, so autogenerate would otherwise propose dropping them
# every time, same reasoning as goose_seed_revisions below.
_LANGGRAPH_CHECKPOINT_TABLES = {
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
}

# `pg_partman`-managed child partitions of `llm_usage`/`trace_scores`
# (ADR 0021) — e.g. `llm_usage_p20260710`, `llm_usage_default`. Only the
# partitioned *parent* tables are declared in `models.py`; the children are
# DDL-only objects `partman` creates/drops on its own schedule, so
# autogenerate must never propose dropping/altering them.
_PARTMAN_CHILD_PATTERN = re.compile(r"^(llm_usage|trace_scores)_(p\d{8}|default)$")


# `chunks.tsv`/`entities.tsv` are Postgres *generated* `tsvector` columns
# (+ their GIN indexes), created by raw DDL in a hand-authored migration
# because a GENERATED ALWAYS AS expression has no SQLModel equivalent. They
# are therefore absent from `models.py`, and autogenerate would propose
# dropping them on every run.
_GENERATED_COLUMNS = {("chunks", "tsv"), ("entities", "tsv")}
_GENERATED_INDEXES = {"ix_chunks_tsv", "ix_entities_tsv"}


def include_object(object, name, type_, reflected, compare_to):
    if type_ == "column" and (getattr(object.table, "name", None), name) in _GENERATED_COLUMNS:
        return False
    if type_ == "index" and name in _GENERATED_INDEXES:
        return False
    # goose_seed_revisions is goose's own tracking table for db/seed/*.sql
    # (see `just seed`) — not part of the app's schema, so autogenerate
    # must never propose dropping/altering it.
    if type_ == "table" and name == "goose_seed_revisions":
        return False
    if type_ == "table" and name in _LANGGRAPH_CHECKPOINT_TABLES:
        return False
    if type_ == "table" and _PARTMAN_CHILD_PATTERN.match(name):
        return False
    if type_ == "index" and getattr(object, "table", None) is not None:
        if object.table.name in _LANGGRAPH_CHECKPOINT_TABLES:
            return False
        if _PARTMAN_CHILD_PATTERN.match(object.table.name):
            return False
    return True


def process_revision_directives(context, revision, directives):
    # Use a sortable YYYYMMDDHHMMSS revision id instead of alembic's default
    # random hex, so `alembic/versions/` filenames sort in creation order.
    directives[0].rev_id = datetime.now().strftime("%Y%m%d%H%M%S")


# Overrides alembic.ini's placeholder URL with the app's own settings (same
# env/.env file the FastAPI app reads), so there's one source of truth for
# the database location instead of keeping it in sync in two places.
config.set_main_option("sqlalchemy.url", get_storage_settings().database_url)

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        process_revision_directives=process_revision_directives,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        process_revision_directives=process_revision_directives,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """In this scenario we need to create an Engine
    and associate a connection with the context.

    """

    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""

    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
