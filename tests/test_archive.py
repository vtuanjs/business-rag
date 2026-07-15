"""Unit tests for `observability.archive`'s pure/`ObjectStore`-only pieces
(env-var cutoffs, key naming, the export marker). The DB-touching parts
(`_export_day`/`_drop_day`/`archive_old_traces`) talk to Postgres over a raw
`asyncpg` connection with no ORM seam to stub — same as the rest of this
module, they're exercised via `just archive-traces` against real infra, not
the offline test suite (`.claude/rules/style-and-tests.md`: no real
Postgres/RustFS in tests)."""

from datetime import date, timedelta

from observability.archive import (
    _archived_marker_key,
    _archived_marker_time,
    _drop_grace_days,
    _retention_days,
    archive_object_key,
)
from pkg.utils import naive_utcnow
from tests.conftest import FakeObjectStore


def test_retention_days_defaults_to_30(monkeypatch):
    monkeypatch.delenv("TRACE_ARCHIVE_RETENTION_DAYS", raising=False)
    assert _retention_days() == 30


def test_retention_days_reads_env(monkeypatch):
    monkeypatch.setenv("TRACE_ARCHIVE_RETENTION_DAYS", "3")
    assert _retention_days() == 3


def test_retention_days_falls_back_on_invalid_value(monkeypatch):
    monkeypatch.setenv("TRACE_ARCHIVE_RETENTION_DAYS", "not-a-number")
    assert _retention_days() == 30


def test_drop_grace_days_defaults_to_3(monkeypatch):
    monkeypatch.delenv("TRACE_DROP_ARCHIVE_DAYS", raising=False)
    assert _drop_grace_days() == 3


def test_drop_grace_days_reads_env(monkeypatch):
    monkeypatch.setenv("TRACE_DROP_ARCHIVE_DAYS", "7")
    assert _drop_grace_days() == 7


def test_drop_grace_days_falls_back_on_invalid_value(monkeypatch):
    monkeypatch.setenv("TRACE_DROP_ARCHIVE_DAYS", "not-a-number")
    assert _drop_grace_days() == 3


def test_archive_object_key_shape():
    assert (
        archive_object_key("trace_spans", date(2026, 6, 1))
        == "trace_archive/trace_spans/2026-06-01.parquet"
    )


def test_archived_marker_key_shape():
    assert _archived_marker_key(date(2026, 6, 1)) == "trace_archive/_archived_at/2026-06-01.txt"


async def test_archived_marker_time_none_when_not_exported():
    store = FakeObjectStore()
    assert await _archived_marker_time(store, date(2026, 6, 1)) is None


async def test_archived_marker_time_parses_written_marker():
    store = FakeObjectStore()
    day = date(2026, 6, 1)
    stamped = naive_utcnow() - timedelta(days=1)
    await store.put(
        _archived_marker_key(day), stamped.isoformat().encode(), content_type="text/plain"
    )

    marker_time = await _archived_marker_time(store, day)
    assert marker_time == stamped
