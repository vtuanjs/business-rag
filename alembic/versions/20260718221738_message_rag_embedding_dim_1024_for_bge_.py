"""message=rag embedding dim 1024 for bge-m3 multilingual

Revision ID: 20260718221738
Revises: 20260717225653
Create Date: 2026-07-18 22:17:38.874758

Switches the RAG embedding space from nomic-embed-text-v1.5 (768, English-centric)
to BAAI/bge-m3 (1024, multilingual — 100+ languages incl. Vietnamese/Japanese),
matching the bge-reranker-v2-m3 reranker already in use. The dimension is
hardcoded in lockstep with `storages.postgres.models.RAG_EMBEDDING_DIM`.

Existing RAG vectors are 768-wide and cannot be cast to 1024, so this is applied
to a rebuilt database — the corpus must be re-ingested afterwards to repopulate
`chunks`/`figures`/`entities` embeddings in the new space.

Also retunes the `tsv` generated column from the `english` text-search config to
`simple`: English stemming is wrong for Vietnamese/Japanese text, while `simple`
does no stemming and just tokenises. (Japanese still tokenises poorly under
`simple` — it isn't space-delimited — so Japanese lexical recall leans on the
dense channel; proper Japanese FTS would need an extension like pgroonga.)

Autogenerate's other diffs were dropped as known false positives: the
`llm_usage_p*` partitions are created at runtime by pg_partman, and `chunks.tsv`
is a generated column added via raw `op.execute` — neither is declared in
`models.py`, so autogenerate wants to drop them every time.
"""

from typing import Sequence, Union

import pgvector
import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260718221738"
down_revision: Union[str, Sequence[str], None] = "20260717225653"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# RAG embedding columns, all in the one space that changes dimension together.
_EMBEDDING_TABLES = ("chunks", "figures", "entities")
_OLD_DIM = 768
_NEW_DIM = 1024

# The `tsv` generated-column expression. Only the text-search config changes
# here; the column list matches the previous migration (header + expansion + body).
_TSV_COLUMNS = "coalesce(context_header, '') || ' ' || coalesce(expansion, '') || ' ' || text"
_TSV_EXPR_OLD = f"to_tsvector('english', {_TSV_COLUMNS})"
_TSV_EXPR_NEW = f"to_tsvector('simple', {_TSV_COLUMNS})"


def _rebuild_tsv(expression: str) -> None:
    """Drop and recreate the generated `tsv` column + its GIN index with the
    given expression — same approach as the migration that introduced
    `expansion`: `ALTER ... SET EXPRESSION` isn't supported on older PG, and
    recreating recomputes every existing row against the new config."""
    op.drop_index("ix_chunks_tsv", table_name="chunks")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv")
    op.execute(
        f"ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS ({expression}) STORED"
    )
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")


def _set_embedding_dim(dim: int, existing_dim: int) -> None:
    for table in _EMBEDDING_TABLES:
        op.alter_column(
            table,
            "embedding",
            existing_type=pgvector.sqlalchemy.halfvec.HALFVEC(dim=existing_dim),
            type_=pgvector.sqlalchemy.halfvec.HALFVEC(dim=dim).with_variant(sa.JSON(), "sqlite"),
            existing_nullable=True,
            postgresql_using=f"embedding::halfvec({dim})",
        )


def upgrade() -> None:
    """Upgrade schema."""
    _set_embedding_dim(_NEW_DIM, _OLD_DIM)
    _rebuild_tsv(_TSV_EXPR_NEW)


def downgrade() -> None:
    """Downgrade schema."""
    _rebuild_tsv(_TSV_EXPR_OLD)
    _set_embedding_dim(_OLD_DIM, _NEW_DIM)
