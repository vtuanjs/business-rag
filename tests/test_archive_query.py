"""Unit tests for `observability.archive_query` — reading an archived
session's rows back out of Parquet via DuckDB, and the on-disk cache that
avoids re-downloading the same day's file on every call."""

from datetime import date
from pathlib import Path

import duckdb

from observability.archive import archive_object_key
from observability.archive_query import query_archived_spans
from tests.conftest import FakeObjectStore


class _CountingObjectStore(FakeObjectStore):
    """Wraps `FakeObjectStore` to count `get` calls, so a test can assert
    the on-disk cache actually short-circuits a second download."""

    def __init__(self) -> None:
        super().__init__()
        self.get_calls = 0

    async def get(self, key: str) -> tuple[bytes, str]:
        self.get_calls += 1
        return await super().get(key)


def _spans_parquet_bytes(tmp_path: Path, *, session_id: str) -> bytes:
    parquet_path = tmp_path / "spans.parquet"
    con = duckdb.connect()
    con.execute("CREATE TABLE spans (id VARCHAR, session_id VARCHAR, name VARCHAR)")
    con.execute("INSERT INTO spans VALUES (?, ?, ?)", ["span-1", session_id, "chat_reply"])
    con.execute(f"COPY spans TO '{parquet_path}' (FORMAT PARQUET)")
    return parquet_path.read_bytes()


async def test_query_archived_spans_returns_rows_for_session(tmp_path):
    store = _CountingObjectStore()
    day = date(2026, 6, 1)
    await store.put(
        archive_object_key("trace_spans", day),
        _spans_parquet_bytes(tmp_path, session_id="s1"),
        content_type="application/vnd.apache.parquet",
    )

    rows = await query_archived_spans(store, f"trace_archive/{day.isoformat()}", "s1")
    assert len(rows) == 1
    assert rows[0]["name"] == "chat_reply"


async def test_query_archived_spans_missing_object_returns_empty(tmp_path):
    store = _CountingObjectStore()
    rows = await query_archived_spans(store, "trace_archive/2026-06-01", "s1")
    assert rows == []


async def test_repeated_queries_for_same_day_download_only_once(tmp_path):
    store = _CountingObjectStore()
    day = date(2026, 6, 1)
    await store.put(
        archive_object_key("trace_spans", day),
        _spans_parquet_bytes(tmp_path, session_id="s1"),
        content_type="application/vnd.apache.parquet",
    )

    archive_key = f"trace_archive/{day.isoformat()}"
    await query_archived_spans(store, archive_key, "s1")
    await query_archived_spans(store, archive_key, "s1")
    await query_archived_spans(store, archive_key, "s1")

    assert store.get_calls == 1
