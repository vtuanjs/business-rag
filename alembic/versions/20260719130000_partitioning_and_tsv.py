"""partition llm_usage/trace_scores by day; chunks.tsv generated column

Revision ID: 20260719130000
Revises: 20260719121000
Create Date: 2026-07-19 13:00:00.000000

Hand-authored — the second half of the documented exception to "never author
a migration by hand" (`.claude/rules/architecture.md`), covering everything
the schema migration before it *cannot* express as a SQLModel diff:

- **Native day-partitioning** (ADR 0021) for `llm_usage` and `trace_scores`,
  wired to `pg_partman` with `retention = '30 days'`. `models.py` declares
  both as plain tables — only their composite PKs (`id, started_at` /
  `id, created_at`) hint at it, since Postgres requires the partition key in
  the primary key. Keep the two sides in lockstep. Postgres cannot convert a
  plain table into a partitioned one via `ALTER TABLE`, so each is dropped
  and recreated here; that is free because the schema migration just created
  them empty. pg_partman's own partition drop is the sole retention
  mechanism — there is no archiver (ADR 0021 deleted it). 30 days clears
  drift's 7+21-day window with room to spare.

- **`chunks.tsv`**, a Postgres `GENERATED ALWAYS AS ... STORED` tsvector
  column plus its GIN index — the sparse-retrieval channel. It spans
  `context_header || expansion || text`, the same three strings concatenated
  into the dense embedding (`ingestion.sync._embed_chunks`), so lexical and
  dense search see identical text. The text-search config is `simple`, not
  `english`: English stemming is wrong for a multilingual corpus, while
  `simple` only tokenises. (Japanese still tokenises poorly under `simple` —
  it isn't space-delimited — so Japanese lexical recall leans on the dense
  channel; proper Japanese FTS would need an extension like pgroonga.)
  A generated column has no SQLModel equivalent, so `alembic/env.py`'s
  `include_object` excludes it from autogenerate rather than letting every
  future run propose dropping it.
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260719130000"
down_revision: Union[str, Sequence[str], None] = "20260719121000"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# How long a day-partition survives before pg_partman's background worker
# (`pg_partman_bgw`) drops it outright.
_RETENTION = "30 days"

# The `tsv` generated-column expression. `simple` (no stemming) over the same
# three fields that make up the embedded text.
_TSV_EXPR = (
    "to_tsvector('simple', "
    "coalesce(context_header, '') || ' ' || coalesce(expansion, '') || ' ' || text)"
)


def _partition(table: str, control: str) -> None:
    """Register an existing table with pg_partman as a daily range partition
    set, with retention enabled."""
    op.execute(
        f"""
        SELECT partman.create_parent(
            p_parent_table := 'public.{table}',
            p_control := '{control}',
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
        WHERE parent_table = 'public.{table}'
        """
    )


def upgrade() -> None:
    # --- llm_usage: rebuild as partitioned ----------------------------
    op.execute("DROP TABLE llm_usage")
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
    op.execute("CREATE INDEX ix_llm_usage_model_id ON llm_usage (model_id)")
    op.execute("CREATE INDEX ix_llm_usage_provider ON llm_usage (provider)")
    op.execute("CREATE INDEX ix_llm_usage_session_id ON llm_usage (session_id)")
    op.execute("CREATE INDEX ix_llm_usage_started_at ON llm_usage (started_at)")
    _partition("llm_usage", "started_at")

    # --- trace_scores: rebuild as partitioned -------------------------
    op.execute("DROP TABLE trace_scores")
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
    op.execute("CREATE INDEX ix_trace_scores_created_at ON trace_scores (created_at)")
    op.execute("CREATE INDEX ix_trace_scores_name ON trace_scores (name)")
    op.execute("CREATE INDEX ix_trace_scores_session_id ON trace_scores (session_id)")
    op.execute("CREATE INDEX ix_trace_scores_span_id ON trace_scores (span_id)")
    _partition("trace_scores", "created_at")

    # --- chunks.tsv generated column + GIN index ----------------------
    op.execute(
        f"ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS ({_TSV_EXPR}) STORED"
    )
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("ix_chunks_tsv", table_name="chunks")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv")

    # Drop the partition sets (parent + every child) and hand both tables
    # back as the plain, unpartitioned ones the schema migration created.
    for table in ("trace_scores", "llm_usage"):
        op.execute(f"DELETE FROM partman.part_config WHERE parent_table = 'public.{table}'")
        op.execute(f"DROP TABLE {table} CASCADE")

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
        )
        """
    )
    op.execute("CREATE INDEX ix_llm_usage_model_id ON llm_usage (model_id)")
    op.execute("CREATE INDEX ix_llm_usage_provider ON llm_usage (provider)")
    op.execute("CREATE INDEX ix_llm_usage_session_id ON llm_usage (session_id)")
    op.execute("CREATE INDEX ix_llm_usage_started_at ON llm_usage (started_at)")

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
        )
        """
    )
    op.execute("CREATE INDEX ix_trace_scores_created_at ON trace_scores (created_at)")
    op.execute("CREATE INDEX ix_trace_scores_name ON trace_scores (name)")
    op.execute("CREATE INDEX ix_trace_scores_session_id ON trace_scores (session_id)")
    op.execute("CREATE INDEX ix_trace_scores_span_id ON trace_scores (span_id)")
