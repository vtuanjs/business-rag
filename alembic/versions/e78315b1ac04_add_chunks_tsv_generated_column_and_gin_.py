"""add chunks tsv generated column and gin index

Revision ID: e78315b1ac04
Revises: 20260716115750
Create Date: 2026-07-16 12:02:16.506359

"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "e78315b1ac04"
down_revision: Union[str, Sequence[str], None] = "20260716115750"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(
        "ALTER TABLE chunks ADD COLUMN tsv tsvector "
        "GENERATED ALWAYS AS ("
        "  to_tsvector('english', coalesce(context_header, '') || ' ' || text)"
        ") STORED"
    )
    op.create_index(
        "ix_chunks_tsv",
        "chunks",
        ["tsv"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chunks_tsv", table_name="chunks")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv")
