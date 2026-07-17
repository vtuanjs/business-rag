"""drop trace_spans, add llm_usage, re-enable partition retention

Revision ID: 20260717163000
Revises: 20260717145823
Create Date: 2026-07-17 16:30:00.000000

Hand-authored (ADR 0021, superseding ADR 0010's archive machinery) — the
same documented exception as the two migrations before it: creating a native
range-partitioned table + wiring `pg_partman`, and editing
`partman.part_config`, cannot be expressed as a SQLModel diff, so there is
nothing for `--autogenerate` to produce. `models.py`'s new `LlmUsage`
(composite PK `id, started_at`) and the dropped `TraceSpan` are the
model-level reflection of this migration; keep them in lockstep.

Three changes:

- **Drop `trace_spans`** entirely. Full span waterfalls now live in Jaeger
  (sampled), not this database — `UsageSpanProcessor` keeps only what has to
  be complete. `DROP TABLE ... CASCADE` takes the partitioned parent and
  every day-partition with it; the `partman.part_config` row goes too.
- **Add `llm_usage`**, partitioned by day on `started_at`, same shape and
  pg_partman wiring `trace_spans` had — one row per model attempt, the
  source for `/admin/stats`, `daily_stats`, and drift's cost/latency signals.
- **Re-enable partition retention** on `trace_scores` and `llm_usage`:
  `retention = '30 days'`, `retention_keep_table = false`, so
  `pg_partman_bgw` drops a day-partition once it ages out. This reverses
  `20260711190326_pg_partman_creation_only_no_retention.py`, which cleared
  retention precisely because `observability/archive.py` was then the sole
  thing allowed to drop partition data. That archiver is gone, so partman's
  own drop is once again the one retention mechanism — and the only one
  needed, since there is no cold-storage export to gate it behind any more.
  30 days clears drift's 7+21-day window (ADR 0021) with room to spare.
"""

from typing import Sequence, Union

from alembic import op

revision: str = "20260717163000"
down_revision: Union[str, Sequence[str], None] = "20260717145823"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_RETENTION = "30 days"


def upgrade() -> None:
    # --- drop trace_spans (parent + partitions + partman config) ------
    op.execute("DELETE FROM partman.part_config WHERE parent_table = 'public.trace_spans'")
    op.execute("DROP TABLE IF EXISTS trace_spans CASCADE")

    # --- create llm_usage, partitioned by day -------------------------
    op.execute(
        """
        CREATE TABLE llm_usage (
            id VARCHAR NOT NULL,
            session_id VARCHAR NOT NULL,
            model_id VARCHAR,
            provider VARCHAR,
            outcome VARCHAR,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cost_usd DOUBLE PRECISION,
            ttft_ms DOUBLE PRECISION,
            duration_ms DOUBLE PRECISION,
            started_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
            PRIMARY KEY (id, started_at),
            FOREIGN KEY (session_id) REFERENCES trace_sessions (id)
        ) PARTITION BY RANGE (started_at)
        """
    )
    op.execute("CREATE INDEX ix_llm_usage_session_id ON llm_usage (session_id)")
    op.execute("CREATE INDEX ix_llm_usage_model_id ON llm_usage (model_id)")
    op.execute("CREATE INDEX ix_llm_usage_provider ON llm_usage (provider)")
    op.execute("CREATE INDEX ix_llm_usage_started_at ON llm_usage (started_at)")
    op.execute(
        """
        SELECT partman.create_parent(
            p_parent_table := 'public.llm_usage',
            p_control := 'started_at',
            p_interval := '1 day',
            p_premake := 7
        )
        """
    )
    op.execute(
        f"""
        UPDATE partman.part_config
        SET retention = '{_RETENTION}',
            retention_keep_table = false,
            infinite_time_partitions = true
        WHERE parent_table = 'public.llm_usage'
        """
    )

    # --- re-enable partman retention on trace_scores ------------------
    op.execute(
        f"""
        UPDATE partman.part_config
        SET retention = '{_RETENTION}',
            retention_keep_table = false
        WHERE parent_table = 'public.trace_scores'
        """
    )

    # --- drop the archive pointer columns off trace_sessions ----------
    op.execute("DROP INDEX IF EXISTS ix_trace_sessions_archived_at")
    op.execute("ALTER TABLE trace_sessions DROP COLUMN IF EXISTS archived_at")
    op.execute("ALTER TABLE trace_sessions DROP COLUMN IF EXISTS archive_key")


def downgrade() -> None:
    op.execute("ALTER TABLE trace_sessions ADD COLUMN archive_key VARCHAR")
    op.execute("ALTER TABLE trace_sessions ADD COLUMN archived_at TIMESTAMP WITHOUT TIME ZONE")
    op.execute("CREATE INDEX ix_trace_sessions_archived_at ON trace_sessions (archived_at)")

    # Back to archiver-owned retention (partman creation-only) on trace_scores.
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = NULL,
            retention_keep_table = false
        WHERE parent_table = 'public.trace_scores'
        """
    )

    op.execute("DELETE FROM partman.part_config WHERE parent_table = 'public.llm_usage'")
    op.execute("DROP TABLE IF EXISTS llm_usage CASCADE")

    # Recreate trace_spans as it was before this migration (partitioned,
    # archiver-owned retention = NULL) so the down-path lands on the schema
    # 20260711190326 left behind.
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
    op.execute(
        """
        SELECT partman.create_parent(
            p_parent_table := 'public.trace_spans',
            p_control := 'started_at',
            p_interval := '1 day',
            p_premake := 7
        )
        """
    )
    op.execute(
        """
        UPDATE partman.part_config
        SET retention = NULL,
            retention_keep_table = false,
            infinite_time_partitions = true
        WHERE parent_table = 'public.trace_spans'
        """
    )
