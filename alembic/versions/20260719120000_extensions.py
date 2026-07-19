"""extensions: vector, pgcrypto, pg_partman

Revision ID: 20260719120000
Revises:
Create Date: 2026-07-19 12:00:00.000000

Hand-authored — a deliberate, documented exception to "never author a
migration by hand" (`.claude/rules/architecture.md`). An extension is not a
SQLModel table, so there is nothing for `--autogenerate` to diff; it has to
be declared somewhere, and it has to run *first*: the schema migration that
follows creates `chunks`/`figures`/`entities` with pgvector `HALFVEC`
columns, which do not exist as types until `vector` is installed.

- `vector` (pgvector) — the `VECTOR`/`HALFVEC` column types plus the HNSW
  index method behind every embedding column (`models.py`'s `EmbeddingType`
  / `RagEmbeddingType`).
- `pgcrypto` — `gen_random_uuid()`, used by seed SQL (`db/seed/*.sql`).
- `pg_partman` (into its own `partman` schema) — day-partition creation and
  retention for `llm_usage`/`trace_scores` (ADR 0021), wired up by the
  partitioning migration once those tables exist.
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260719120000"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
    op.execute("CREATE SCHEMA IF NOT EXISTS partman")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_partman SCHEMA partman")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS pg_partman")
    op.execute("DROP SCHEMA IF EXISTS partman CASCADE")
    op.execute("DROP EXTENSION IF EXISTS pgcrypto")
    op.execute("DROP EXTENSION IF EXISTS vector")
