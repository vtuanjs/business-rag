"""partition trace_spans and trace_scores by day via pg_partman

Revision ID: bbc3f86f6d3e
Revises: ffc004959083
Create Date: 2026-07-10 15:49:02.875060

Hand-authored (ADR 0010) — a deliberate, documented exception to
"never author a migration by hand" (`.claude/rules/architecture.md`):
converting an existing table to native range partitioning and wiring up
`pg_partman` cannot be expressed as a SQLModel diff, so there is nothing for
`--autogenerate` to generate here. `models.py`'s composite PKs
(`TraceSpan.id, .started_at` / `TraceScore.id, .created_at`) are the
model-level reflection of the same change this migration performs at the
DB level — keep them in lockstep if either side changes.

Both tables are rebuilt rather than altered in place, since Postgres cannot
convert an existing plain table into a partitioned one via `ALTER TABLE`:
rename old -> `_old`, create the new partitioned parent (identical columns,
composite PK), register it with `pg_partman` with a start partition covering
the oldest existing row so every row has a home partition to route into,
copy the data across, then drop the old table.

Retention is `30 days`, but `retention_keep_table = true` — `pg_partman`'s
own maintenance never drops data, only detaches an out-of-retention
partition from the parent. The only `DROP TABLE` for archived data happens
in `observability/archive.py` (`just archive-traces`), after it has
verified the partition's CSV export landed in RustFS.
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "bbc3f86f6d3e"
down_revision: Union[str, Sequence[str], None] = "ffc004959083"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS partman")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_partman SCHEMA partman")

    # --- trace_spans -------------------------------------------------
    op.execute("ALTER TABLE trace_spans RENAME TO trace_spans_old")
    op.execute("ALTER INDEX ix_trace_spans_session_id RENAME TO ix_trace_spans_old_session_id")
    op.execute("ALTER INDEX ix_trace_spans_parent_id RENAME TO ix_trace_spans_old_parent_id")
    op.execute("ALTER INDEX ix_trace_spans_kind RENAME TO ix_trace_spans_old_kind")
    op.execute("ALTER INDEX ix_trace_spans_started_at RENAME TO ix_trace_spans_old_started_at")
    op.execute(
        "ALTER TABLE trace_spans_old RENAME CONSTRAINT trace_spans_pkey TO trace_spans_old_pkey"
    )
    op.execute(
        "ALTER TABLE trace_spans_old "
        "RENAME CONSTRAINT trace_spans_session_id_fkey TO trace_spans_old_session_id_fkey"
    )

    op.execute(
        """
        CREATE TABLE trace_spans (
            id VARCHAR NOT NULL,
            session_id VARCHAR NOT NULL,
            parent_id VARCHAR,
            name VARCHAR NOT NULL,
            kind VARCHAR NOT NULL,
            model_id VARCHAR,
            provider VARCHAR,
            outcome VARCHAR,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cost_usd DOUBLE PRECISION,
            ttft_ms DOUBLE PRECISION,
            duration_ms DOUBLE PRECISION,
            error VARCHAR,
            attributes JSON NOT NULL,
            started_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (id, started_at),
            FOREIGN KEY (session_id) REFERENCES trace_sessions (id)
        ) PARTITION BY RANGE (started_at)
        """
    )
    op.execute("CREATE INDEX ix_trace_spans_session_id ON trace_spans (session_id)")
    op.execute("CREATE INDEX ix_trace_spans_parent_id ON trace_spans (parent_id)")
    op.execute("CREATE INDEX ix_trace_spans_kind ON trace_spans (kind)")
    op.execute("CREATE INDEX ix_trace_spans_started_at ON trace_spans (started_at)")

    # --- trace_scores ------------------------------------------------
    op.execute("ALTER TABLE trace_scores RENAME TO trace_scores_old")
    op.execute("ALTER INDEX ix_trace_scores_session_id RENAME TO ix_trace_scores_old_session_id")
    op.execute("ALTER INDEX ix_trace_scores_span_id RENAME TO ix_trace_scores_old_span_id")
    op.execute("ALTER INDEX ix_trace_scores_name RENAME TO ix_trace_scores_old_name")
    op.execute(
        "ALTER TABLE trace_scores_old RENAME CONSTRAINT trace_scores_pkey TO trace_scores_old_pkey"
    )
    op.execute(
        "ALTER TABLE trace_scores_old "
        "RENAME CONSTRAINT trace_scores_session_id_fkey TO trace_scores_old_session_id_fkey"
    )

    op.execute(
        """
        CREATE TABLE trace_scores (
            id VARCHAR NOT NULL,
            session_id VARCHAR NOT NULL,
            span_id VARCHAR,
            name VARCHAR NOT NULL,
            data_type VARCHAR NOT NULL,
            value_num DOUBLE PRECISION,
            value_str VARCHAR,
            comment VARCHAR,
            created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (id, created_at),
            FOREIGN KEY (session_id) REFERENCES trace_sessions (id)
        ) PARTITION BY RANGE (created_at)
        """
    )
    op.execute("CREATE INDEX ix_trace_scores_session_id ON trace_scores (session_id)")
    op.execute("CREATE INDEX ix_trace_scores_span_id ON trace_scores (span_id)")
    op.execute("CREATE INDEX ix_trace_scores_name ON trace_scores (name)")
    op.execute("CREATE INDEX ix_trace_scores_created_at ON trace_scores (created_at)")

    # --- pg_partman registration --------------------------------------
    # p_start_partition covers the oldest existing row (falling back to
    # "now" on an empty table) so the backfill INSERT below always has a
    # home partition to route into; pg_partman's own default partition is
    # the safety net for anything still outside that range.
    op.execute(
        """
        DO $$
        DECLARE
            min_started TIMESTAMP;
        BEGIN
            SELECT MIN(started_at) INTO min_started FROM trace_spans_old;
            IF min_started IS NULL THEN
                min_started := now();
            END IF;
            PERFORM partman.create_parent(
                p_parent_table := 'public.trace_spans',
                p_control := 'started_at',
                p_interval := '1 day',
                p_premake := 7,
                p_start_partition := to_char(min_started, 'YYYY-MM-DD')
            );
        END $$
        """
    )
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = '30 days',
            retention_keep_table = true,
            infinite_time_partitions = true
        WHERE parent_table = 'public.trace_spans'
        """
    )

    op.execute(
        """
        DO $$
        DECLARE
            min_created TIMESTAMP;
        BEGIN
            SELECT MIN(created_at) INTO min_created FROM trace_scores_old;
            IF min_created IS NULL THEN
                min_created := now();
            END IF;
            PERFORM partman.create_parent(
                p_parent_table := 'public.trace_scores',
                p_control := 'created_at',
                p_interval := '1 day',
                p_premake := 7,
                p_start_partition := to_char(min_created, 'YYYY-MM-DD')
            );
        END $$
        """
    )
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = '30 days',
            retention_keep_table = true,
            infinite_time_partitions = true
        WHERE parent_table = 'public.trace_scores'
        """
    )

    # --- backfill ------------------------------------------------------
    op.execute("INSERT INTO trace_spans SELECT * FROM trace_spans_old")
    op.execute("INSERT INTO trace_scores SELECT * FROM trace_scores_old")

    op.execute("DROP TABLE trace_spans_old")
    op.execute("DROP TABLE trace_scores_old")


def downgrade() -> None:
    op.execute(
        "DELETE FROM partman.part_config "
        "WHERE parent_table IN ('public.trace_spans', 'public.trace_scores')"
    )
    op.execute("ALTER TABLE trace_spans RENAME TO trace_spans_partitioned")
    op.execute("ALTER TABLE trace_scores RENAME TO trace_scores_partitioned")

    op.execute(
        """
        CREATE TABLE trace_spans (
            id VARCHAR NOT NULL,
            session_id VARCHAR NOT NULL,
            parent_id VARCHAR,
            name VARCHAR NOT NULL,
            kind VARCHAR NOT NULL,
            model_id VARCHAR,
            provider VARCHAR,
            outcome VARCHAR,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cost_usd DOUBLE PRECISION,
            ttft_ms DOUBLE PRECISION,
            duration_ms DOUBLE PRECISION,
            error VARCHAR,
            attributes JSON NOT NULL,
            started_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY (session_id) REFERENCES trace_sessions (id)
        )
        """
    )
    op.execute("CREATE INDEX ix_trace_spans_session_id ON trace_spans (session_id)")
    op.execute("CREATE INDEX ix_trace_spans_parent_id ON trace_spans (parent_id)")
    op.execute("CREATE INDEX ix_trace_spans_kind ON trace_spans (kind)")
    op.execute("CREATE INDEX ix_trace_spans_started_at ON trace_spans (started_at)")
    op.execute("INSERT INTO trace_spans SELECT * FROM trace_spans_partitioned")

    op.execute(
        """
        CREATE TABLE trace_scores (
            id VARCHAR NOT NULL,
            session_id VARCHAR NOT NULL,
            span_id VARCHAR,
            name VARCHAR NOT NULL,
            data_type VARCHAR NOT NULL,
            value_num DOUBLE PRECISION,
            value_str VARCHAR,
            comment VARCHAR,
            created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY (session_id) REFERENCES trace_sessions (id)
        )
        """
    )
    op.execute("CREATE INDEX ix_trace_scores_session_id ON trace_scores (session_id)")
    op.execute("CREATE INDEX ix_trace_scores_span_id ON trace_scores (span_id)")
    op.execute("CREATE INDEX ix_trace_scores_name ON trace_scores (name)")
    op.execute("INSERT INTO trace_scores SELECT * FROM trace_scores_partitioned")

    op.execute("DROP TABLE trace_spans_partitioned")
    op.execute("DROP TABLE trace_scores_partitioned")
