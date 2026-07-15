"""pg_partman: creation only, no retention

Revision ID: 20260711190326
Revises: 20260711163602
Create Date: 2026-07-11 19:03:26.237857

Hand-authored (ADR 0010) — same documented exception as
`bbc3f86f6d3e_partition_trace_spans_and_trace_scores_.py`: `partman.part_config`
isn't a `models.py`-diffable table, so there's nothing for `--autogenerate` to
generate here.

Clears `partman.part_config.retention` (was `'30 days'`) for `trace_spans`/
`trace_scores`, so `pg_partman`'s background worker (`pg_partman_bgw`) only
does partition *creation* (premake, already configured via `p_premake := 7`)
and never attempts its own detach/retention pass. `observability/archive.py`
(`TRACE_ARCHIVE_RETENTION_DAYS`, `just archive-traces`) was already the only
thing that actually drops partition data — `_eligible_days` finds and drops
old day-tables by name directly, regardless of whether `pg_partman` has
detached them — so retention was already redundant there; this just removes
the second, harder-to-see knob so there's exactly one place (the archiver's
env var) controlling how long trace data lives before archival.
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260711190326"
down_revision: Union[str, Sequence[str], None] = "20260711163602"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = NULL,
            retention_keep_table = false
        WHERE parent_table IN ('public.trace_spans', 'public.trace_scores')
        """
    )


def downgrade() -> None:
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = '30 days',
            retention_keep_table = true
        WHERE parent_table IN ('public.trace_spans', 'public.trace_scores')
        """
    )
