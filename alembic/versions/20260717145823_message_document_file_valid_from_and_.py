"""message=document_file_valid_from_and_supersession

Revision ID: 20260717145823
Revises: 20260717140916
Create Date: 2026-07-17 14:58:23.015452

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

# revision identifiers, used by Alembic.
revision: str = "20260717145823"
down_revision: Union[str, Sequence[str], None] = "20260717140916"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The self-referencing FK is named explicitly: autogenerate emits
# `create_foreign_key(None, ...)`, which Postgres would auto-name but
# `downgrade()`'s `drop_constraint` then has no handle to drop.
_SUPERSEDED_FK = "fk_document_files_superseded_by_id_document_files"


def upgrade() -> None:
    """Upgrade schema."""
    # NOTE: hand-trimmed — autogenerate also proposed dropping `chunks.tsv`
    # and its `ix_chunks_tsv` GIN index here. That's the recurring false
    # positive (the column is a Postgres-generated tsvector declared in a
    # migration, deliberately absent from `models.py` since SQLModel can't
    # express a generated column); dropping it would silently kill sparse
    # search.
    op.add_column("document_files", sa.Column("valid_from", sa.Date(), nullable=True))
    op.add_column(
        "document_files",
        sa.Column("superseded_by_id", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
    )
    op.create_index(
        op.f("ix_document_files_superseded_by_id"),
        "document_files",
        ["superseded_by_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_document_files_valid_from"), "document_files", ["valid_from"], unique=False
    )
    op.create_foreign_key(
        _SUPERSEDED_FK, "document_files", "document_files", ["superseded_by_id"], ["id"]
    )


def downgrade() -> None:
    """Downgrade schema."""
    # tsv column/index untouched on upgrade (see NOTE above), so nothing to
    # restore for it here.
    op.drop_constraint(_SUPERSEDED_FK, "document_files", type_="foreignkey")
    op.drop_index(op.f("ix_document_files_valid_from"), table_name="document_files")
    op.drop_index(op.f("ix_document_files_superseded_by_id"), table_name="document_files")
    op.drop_column("document_files", "superseded_by_id")
    op.drop_column("document_files", "valid_from")
