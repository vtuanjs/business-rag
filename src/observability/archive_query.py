"""Reads a single session's rows back out of an archived `trace_spans`/
`trace_scores` Parquet day (`observability.archive`, ADR 0010), for
`/admin`'s session detail view once that day's live partition has been
exported+dropped. `TraceSession.archive_key` is the index that says *which
day* to open (stamped by the archiver) — this module never scans more than
that one day's two files, each filtered by `session_id` via DuckDB.

DuckDB runs entirely against bytes already fetched through the injected
`ObjectStore`; it never talks to RustFS/S3 directly, so `ObjectStore` stays
the only configured object-storage access point. Downloaded files are kept
in a local on-disk cache (`_CACHE_DIR`) keyed by `(table, day)` instead of
being re-fetched per call — an archived day's Parquet file is write-once
(the archiver never rewrites a day once exported), so there's no
invalidation to reason about, just an existence check. `_MAX_CACHED_FILES`
bounds how much of that ever accumulates on disk over a long-running
container's lifetime (oldest-by-mtime evicted first).

Standalone, same rule as `observability.archive`/`observability.otel`: no
tutor-domain import, depends only on `storages` (`ObjectStore`). Returns
plain dicts (every value a string, since the archive is written with
`all_varchar=true`) rather than typed API models — `api.admin` (the one
package allowed to depend on both this and the wire schemas) does the
reshaping into `SpanSummary`/`ScoreSummary`.
"""

import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from observability.archive import _ARCHIVE_PREFIX, archive_object_key
from storages.interface import ObjectStore

_CACHE_DIR = Path(tempfile.gettempdir()) / "ai_tutor_trace_archive_cache"
_MAX_CACHED_FILES = 20


def _cache_path(table: str, day: date) -> Path:
    return _CACHE_DIR / f"{table}_{day.isoformat()}.parquet"


def _write_cache_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _evict_oldest_if_over_capacity() -> None:
    cached = sorted(_CACHE_DIR.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    for stale in cached[: max(0, len(cached) - _MAX_CACHED_FILES)]:
        stale.unlink(missing_ok=True)


async def _local_copy(object_store: ObjectStore, table: str, day: date) -> Path | None:
    """Local path to this day's archived Parquet file, downloading it once
    and caching it thereafter. `None` if the object doesn't exist (e.g. the
    day isn't archived, or a bad key)."""
    path = _cache_path(table, day)
    if path.exists():
        return path
    try:
        data, _ = await object_store.get(archive_object_key(table, day))
    except Exception:
        return None
    _write_cache_atomic(path, data)
    _evict_oldest_if_over_capacity()
    return path


async def _query_table(
    object_store: ObjectStore, table: str, day: date, session_id: str
) -> list[dict[str, Any]]:
    path = await _local_copy(object_store, table, day)
    if path is None:
        return []
    con = duckdb.connect()
    result = con.execute(f"SELECT * FROM read_parquet('{path}') WHERE session_id = ?", [session_id])
    columns = [d[0] for d in result.description]
    return [dict(zip(columns, row, strict=True)) for row in result.fetchall()]


def _day_from_archive_key(archive_key: str) -> date:
    return date.fromisoformat(archive_key.removeprefix(f"{_ARCHIVE_PREFIX}/"))


async def query_archived_spans(
    object_store: ObjectStore, archive_key: str, session_id: str
) -> list[dict[str, Any]]:
    return await _query_table(
        object_store, "trace_spans", _day_from_archive_key(archive_key), session_id
    )


async def query_archived_scores(
    object_store: ObjectStore, archive_key: str, session_id: str
) -> list[dict[str, Any]]:
    return await _query_table(
        object_store, "trace_scores", _day_from_archive_key(archive_key), session_id
    )
