"""message=add chunk expansion doc2query column

Revision ID: 20260717225653
Revises: 20260717163000
Create Date: 2026-07-17 22:56:53.479650

Adds `chunks.expansion` (Doc2Query text from `ingestion.expand`) and rebuilds
the `chunks.tsv` generated column so full-text search spans
`context_header || expansion || text` — the same three concatenated into the
dense embedding (`ingestion.sync._embed_chunks`). The tsv column is a
Postgres-generated `tsvector` (originally created by op.execute in migration
e78315b1ac04, never expressible in the SQLModel class), so it is dropped and
recreated by hand here rather than via autogenerate — the sanctioned exception
for this one generated column. Autogenerate's other proposals for this
revision (dropping every `llm_usage_p*` pg_partman partition + the plain
tsv/ix_chunks_tsv drop) were false positives and are omitted.
"""

from typing import Sequence, Union

import sqlmodel
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "20260717225653"
down_revision: Union[str, Sequence[str], None] = "20260717163000"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The `tsv` generated-column expression, before and after this migration. The
# new one folds `expansion` in between the header and the body so lexical
# search matches the Doc2Query text too.
_TSV_EXPR_OLD = "to_tsvector('english', coalesce(context_header, '') || ' ' || text)"
_TSV_EXPR_NEW = (
    "to_tsvector('english', "
    "coalesce(context_header, '') || ' ' || coalesce(expansion, '') || ' ' || text)"
)


def _rebuild_tsv(expression: str) -> None:
    """Drop and recreate the generated `tsv` column + its GIN index with the
    given expression. Recreating (not `ALTER ... SET EXPRESSION`, unsupported
    on older PG) recomputes every existing row's tsvector against the new
    expression, so already-ingested chunks pick up their expansion terms."""
    op.drop_index("ix_chunks_tsv", table_name="chunks")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv")
    op.execute(
        f"ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS ({expression}) STORED"
    )
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "chunks", sa.Column("expansion", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
    )
    _rebuild_tsv(_TSV_EXPR_NEW)


def downgrade() -> None:
    """Downgrade schema."""
    _rebuild_tsv(_TSV_EXPR_OLD)
    op.drop_column("chunks", "expansion")
