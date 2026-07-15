"""Archives `pg_partman`-managed daily partitions of `trace_spans`/
`trace_scores` (ADR 0010) in two decoupled phases, each on its own env-var
cutoff:

1. **Export** — once a day's partition is older than
   `TRACE_ARCHIVE_RETENTION_DAYS` (default 30), export it to Parquet (via
   DuckDB, converting from Postgres's own CSV `COPY` output), upload to
   RustFS, and verify the upload. The live partition is left untouched — a
   small marker object (`trace_archive/_archived_at/<day>.txt`, the export
   timestamp) is written on success so a later run can tell this day is
   already exported without re-exporting it, and so phase 2 knows how long
   it's been sitting archived-but-live.
2. **Drop** — once a day has been sitting exported for at least
   `TRACE_DROP_ARCHIVE_DAYS` (default 3) since its export marker was
   written, `DROP TABLE` the now-redundant live partition and stamp every
   `TraceSession` in that day `archived_at`/`archive_key`.

Splitting these lets a verified-but-still-live partition sit around for a
grace window — `TRACE_DROP_ARCHIVE_DAYS` worth of time to confirm the
Parquet archive reads back correctly (`observability.archive_query`) before
the only irreversible step (`DROP TABLE`) runs — rather than risking data on
one export-then-immediately-drop pass. `pg_partman`'s own `part_config` only
handles partition *creation* (premake) now, not retention — this module is
the sole place trace data is ever deleted, and only after an upload is
confirmed *and* that grace window has elapsed.

A day whose partition has already been dropped by a prior run simply
doesn't show up in `_eligible_days` again, so re-running either phase is
idempotent; a day where export/verify failed is left alone (partition
intact, no marker written) for the next run to retry.

Standalone, same rule as `observability.otel`: no tutor-domain import,
depends only on `storages` (`SessionStore`, `ObjectStore`). Talks to
Postgres over a raw `asyncpg` connection rather than the ORM — `COPY ... TO
STDOUT` has no SQLAlchemy Core equivalent, and `DROP TABLE <partition>` is
DDL against a table with no `models.py` counterpart of its own.

Run via `just archive-traces` (`python -m observability.archive`) — no
Celery Beat/pg_cron introduced for this one job. `just up-app`'s
"trace-archiver" compose service (`local/docker-compose.yml`) already runs
this on an hourly sleep-loop automatically; `just archive-traces` itself
stays as a manual one-off (forcing a run, or when running infra-only via
`just up` rather than the containerized app).
"""

import hashlib
import io
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import asyncpg
import duckdb

from pkg.utils import naive_utcnow
from storages.interface import ObjectStore
from storages.postgres.settings import get_storage_settings
from storages.providers import get_object_store, get_session_store

logger = logging.getLogger(__name__)

_RETENTION_ENV = "TRACE_ARCHIVE_RETENTION_DAYS"
_DEFAULT_RETENTION_DAYS = 30
_DROP_ENV = "TRACE_DROP_ARCHIVE_DAYS"
_DEFAULT_DROP_DAYS = 3
_ARCHIVE_PREFIX = "trace_archive"
_PARTITION_TABLES = ("trace_spans", "trace_scores")
_DAY_SUFFIX = re.compile(r"^p(\d{8})$")


def archive_object_key(table: str, day: date) -> str:
    """The RustFS key one day's Parquet export for `table` lives at —
    shared with `observability.archive_query` so the read-back path stays
    in lockstep with what this module actually writes."""
    return f"{_ARCHIVE_PREFIX}/{table}/{day.isoformat()}.parquet"


def _archived_marker_key(day: date) -> str:
    """Marks a day as exported+verified (phase 1 done) and records *when*,
    so phase 2 can measure the grace window independently of whether the
    day happens to have any `TraceSession` rows of its own."""
    return f"{_ARCHIVE_PREFIX}/_archived_at/{day.isoformat()}.txt"


def _retention_days() -> int:
    return _int_env(_RETENTION_ENV, _DEFAULT_RETENTION_DAYS)


def _drop_grace_days() -> int:
    return _int_env(_DROP_ENV, _DEFAULT_DROP_DAYS)


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _asyncpg_dsn() -> str:
    # `database_url` is a SQLAlchemy URL (`postgresql+asyncpg://...`);
    # asyncpg's own `connect()` wants the driver suffix stripped.
    return get_storage_settings().database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


@dataclass
class DayExportResult:
    day: date
    exported_tables: list[str] = field(default_factory=list)
    failed: bool = False


@dataclass
class DayDropResult:
    day: date
    dropped_tables: list[str] = field(default_factory=list)
    stamped_sessions: int = 0


async def _eligible_days(conn: asyncpg.Connection, cutoff: date) -> list[date]:
    """Every day, across both partitioned tables, with a partition still
    physically present and older than `cutoff`."""
    days: set[date] = set()
    for base in _PARTITION_TABLES:
        rows = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename LIKE $1",
            f"{base}\\_p%",
        )
        for row in rows:
            match = _DAY_SUFFIX.match(row["tablename"].removeprefix(f"{base}_"))
            if not match:
                continue
            day = datetime.strptime(match.group(1), "%Y%m%d").date()
            if day < cutoff:
                days.add(day)
    return sorted(days)


async def _archived_marker_time(object_store: ObjectStore, day: date) -> datetime | None:
    try:
        data, _ = await object_store.get(_archived_marker_key(day))
    except Exception:
        return None
    return datetime.fromisoformat(data.decode())


async def _export_partition(conn: asyncpg.Connection, table: str) -> bytes | None:
    """`None` if the partition doesn't exist for this day (a table can go a
    day with no rows written to it at all). Postgres's `COPY` only speaks
    CSV, so the row bytes are staged to a temp CSV file and re-encoded to
    Parquet by DuckDB (`all_varchar=true` — the archive is read back by
    `archive_query` and reshaped into typed API models there; keeping every
    column a string here avoids DuckDB's CSV type-sniffing disagreeing with
    the Postgres schema)."""
    exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"public.{table}")
    if not exists:
        return None
    buf = io.BytesIO()
    await conn.copy_from_query(f"SELECT * FROM {table}", output=buf, format="csv", header=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "export.csv"
        parquet_path = Path(tmpdir) / "export.parquet"
        csv_path.write_bytes(buf.getvalue())
        duckdb.sql(
            f"COPY (SELECT * FROM read_csv_auto('{csv_path}', header=true, all_varchar=true)) "
            f"TO '{parquet_path}' (FORMAT PARQUET)"
        )
        return parquet_path.read_bytes()


async def _export_day(
    conn: asyncpg.Connection, object_store: ObjectStore, day: date
) -> DayExportResult:
    """Phase 1: export+verify only — never touches the live partition. On
    full success, writes the marker phase 2 watches."""
    result = DayExportResult(day=day)
    all_verified = True

    for base in _PARTITION_TABLES:
        table = f"{base}_p{day:%Y%m%d}"
        assert re.fullmatch(
            rf"{re.escape(base)}_p\d{{8}}", table
        )  # built only from `day`/`base` above

        payload = await _export_partition(conn, table)
        if payload is None:
            continue

        key = archive_object_key(base, day)
        try:
            await object_store.put(key, payload, content_type="application/vnd.apache.parquet")
            downloaded, _ = await object_store.get(key)
            if hashlib.sha256(downloaded).digest() != hashlib.sha256(payload).digest():
                raise ValueError("uploaded object does not match the exported bytes")
        except Exception:
            logger.exception(
                "trace archive upload/verify failed for %s — will retry next run", table
            )
            all_verified = False
            continue

        result.exported_tables.append(table)

    if not all_verified:
        result.failed = True
        return result

    await object_store.put(
        _archived_marker_key(day),
        naive_utcnow().isoformat().encode(),
        content_type="text/plain",
    )
    return result


async def _drop_day(
    conn: asyncpg.Connection, object_store: ObjectStore, day: date
) -> DayDropResult | None:
    """Phase 2: drop the live partition, but only once its export marker is
    at least `TRACE_DROP_ARCHIVE_DAYS` old. Returns `None` if the day isn't
    exported yet or is still within its grace window — nothing to do."""
    marker_time = await _archived_marker_time(object_store, day)
    if marker_time is None:
        return None
    if naive_utcnow() - marker_time < timedelta(days=_drop_grace_days()):
        return None

    result = DayDropResult(day=day)
    for base in _PARTITION_TABLES:
        table = f"{base}_p{day:%Y%m%d}"
        assert re.fullmatch(
            rf"{re.escape(base)}_p\d{{8}}", table
        )  # built only from `day`/`base` above
        exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", f"public.{table}")
        if not exists:
            continue
        await conn.execute(f"DROP TABLE {table}")
        result.dropped_tables.append(table)

    day_start = datetime.combine(day, datetime.min.time())
    day_end = day_start + timedelta(days=1)
    async with get_session_store() as store:
        result.stamped_sessions = await store.stamp_archived(
            started_after=day_start,
            started_before=day_end,
            archive_key=f"{_ARCHIVE_PREFIX}/{day.isoformat()}",
            archived_at=naive_utcnow(),
        )
    return result


async def archive_old_traces() -> tuple[list[DayExportResult], list[DayDropResult]]:
    export_cutoff = naive_utcnow().date() - timedelta(days=_retention_days())
    object_store = await get_object_store()
    conn = await asyncpg.connect(_asyncpg_dsn())
    try:
        export_results = []
        for day in await _eligible_days(conn, export_cutoff):
            if await _archived_marker_time(object_store, day) is not None:
                continue  # already exported — just waiting out the drop grace window
            result = await _export_day(conn, object_store, day)
            export_results.append(result)
            logger.info(
                "trace export: day=%s exported_tables=%s failed=%s",
                day,
                result.exported_tables,
                result.failed,
            )

        # Any live day-partition is a drop candidate; `_drop_day` itself
        # gates on the export marker + grace window, so this deliberately
        # doesn't pre-filter by age the way the export phase's cutoff does.
        drop_results = []
        for day in await _eligible_days(conn, naive_utcnow().date()):
            result = await _drop_day(conn, object_store, day)
            if result is None:
                continue
            drop_results.append(result)
            logger.info(
                "trace drop: day=%s dropped_tables=%s stamped_sessions=%d",
                day,
                result.dropped_tables,
                result.stamped_sessions,
            )

        return export_results, drop_results
    finally:
        await conn.close()


def main() -> None:
    import asyncio

    logging.basicConfig(level=logging.INFO)
    export_results, drop_results = asyncio.run(archive_old_traces())
    failed_exports = [r for r in export_results if r.failed]
    print(
        f"exported {len(export_results)} day(s), {len(failed_exports)} failed (will retry); "
        f"dropped {len(drop_results)} day(s)"
    )
    if failed_exports:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
