"""API tests for the `/admin` sessions/traces surface (`api.admin`):
the admin gate, listing sessions with filters/pagination, and the session
detail view's span/score waterfall. Rows are seeded directly through the
shared in-memory session, same as `test_admin.py`/`test_trace_store.py`."""

import tempfile
from datetime import date
from pathlib import Path

import pytest

from pkg.utils import naive_utcnow
from storages import TraceSessionKind
from tests.factories import make_trace_score, make_trace_session, make_trace_span


async def _seed_session(session_factory, **overrides) -> str:
    async with session_factory() as session:
        row = make_trace_session(**overrides)
        session.add(row)
        await session.commit()
        return row.id


async def _seed_span(session_factory, *, session_id: str, **overrides) -> str:
    async with session_factory() as session:
        row = make_trace_span(session_id=session_id, **overrides)
        session.add(row)
        await session.commit()
        return row.id


async def _seed_score(session_factory, *, session_id: str, **overrides) -> str:
    async with session_factory() as session:
        row = make_trace_score(session_id=session_id, **overrides)
        session.add(row)
        await session.commit()
        return row.id


async def test_list_sessions_requires_admin(client, auth_headers):
    response = await client.get("/admin/sessions", headers=auth_headers)
    assert response.status_code == 403


async def test_list_sessions_requires_authentication(client):
    response = await client.get("/admin/sessions")
    assert response.status_code == 401


async def test_list_sessions_returns_rows(client, admin_headers, db_session_factory):
    await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT, user_id=7)
    response = await client.get("/admin/sessions", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["has_more"] is False
    assert len(body["items"]) == 1
    assert body["items"][0]["kind"] == "CHAT"
    assert body["items"][0]["user_id"] == 7


async def test_list_sessions_filters_by_kind(client, admin_headers, db_session_factory):
    await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)
    await _seed_session(db_session_factory, kind=TraceSessionKind.EVAL)
    await _seed_session(db_session_factory, kind=TraceSessionKind.EVAL)

    response = await client.get("/admin/sessions?kind=EVAL", headers=admin_headers)
    body = response.json()
    assert len(body["items"]) == 2
    assert all(item["kind"] == "EVAL" for item in body["items"])


async def test_list_sessions_filters_by_user(client, admin_headers, db_session_factory):
    await _seed_session(db_session_factory, user_id=1)
    await _seed_session(db_session_factory, user_id=2)

    response = await client.get("/admin/sessions?user_id=2", headers=admin_headers)
    body = response.json()
    assert [item["user_id"] for item in body["items"]] == [2]


async def test_list_sessions_paginates(client, admin_headers, db_session_factory):
    for _ in range(3):
        await _seed_session(db_session_factory)

    page1 = (await client.get("/admin/sessions?limit=2", headers=admin_headers)).json()
    assert len(page1["items"]) == 2
    assert page1["has_more"] is True

    page2 = (await client.get("/admin/sessions?limit=2&offset=2", headers=admin_headers)).json()
    assert len(page2["items"]) == 1
    assert page2["has_more"] is False


async def test_get_session_returns_detail_with_spans_and_scores(
    client, admin_headers, db_session_factory
):
    session_id = await _seed_session(db_session_factory, kind=TraceSessionKind.HINT)
    await _seed_span(
        db_session_factory,
        session_id=session_id,
        name="generate_hints",
        model_id="openrouter:openai/gpt-4o",
        cost_usd=0.002,
    )
    await _seed_score(db_session_factory, session_id=session_id, name="prompt_version")

    response = await client.get(f"/admin/sessions/{session_id}", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "HINT"
    assert len(body["spans"]) == 1
    assert body["spans"][0]["name"] == "generate_hints"
    assert body["spans"][0]["cost_usd"] == 0.002
    assert len(body["scores"]) == 1
    assert body["scores"][0]["name"] == "prompt_version"
    # Roll-up totals are computed live from `trace_spans`, not read off
    # `TraceSession`'s own (always-null) columns — see
    # `TraceStore.aggregate_for_sessions`.
    assert body["span_count"] == 1
    assert body["total_cost_usd"] == 0.002


async def test_get_archived_session_skips_live_span_query(
    client, admin_headers, db_session_factory
):
    """Once `archived_at` is set (ADR 0010's archiver stamps it after a
    verified export+drop), the detail endpoint must not query
    `trace_spans`/`trace_scores` for rows that no longer exist — any span/
    score seeded here would only appear if that guard were missing. No
    Parquet blob is seeded in the fake object store either, so this also
    covers the "archive file missing" fallback (empty, not a 500)."""
    archived_at = naive_utcnow()
    session_id = await _seed_session(
        db_session_factory,
        kind=TraceSessionKind.CHAT,
        archived_at=archived_at,
        archive_key="trace_archive/2026-06-01",
    )
    await _seed_span(db_session_factory, session_id=session_id, name="should_not_appear")
    await _seed_score(db_session_factory, session_id=session_id, name="should_not_appear")

    response = await client.get(f"/admin/sessions/{session_id}", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["spans"] == []
    assert body["scores"] == []
    assert body["archive_key"] == "trace_archive/2026-06-01"
    assert body["archived_at"] is not None


async def test_get_archived_session_reads_spans_and_scores_from_parquet(
    client, admin_headers, db_session_factory, fake_object_store
):
    """The read-back path (`observability.archive_query`, DuckDB over the
    Parquet the archiver wrote, ADR 0010): a session past retention with a
    real archive blob in object storage should surface its spans/scores
    exactly as the live-query path would, reshaped from the archive's
    string-typed columns back into typed API fields."""
    import duckdb

    from observability.archive import archive_object_key

    day = date(2026, 6, 1)
    session_id = await _seed_session(
        db_session_factory,
        kind=TraceSessionKind.CHAT,
        thread_id="thread-1",
        archived_at=naive_utcnow(),
        archive_key=f"trace_archive/{day.isoformat()}",
    )
    other_session_id = await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)

    with tempfile.TemporaryDirectory() as tmpdir:
        spans_path = Path(tmpdir) / "spans.parquet"
        con = duckdb.connect()
        con.execute(
            "CREATE TABLE spans (id VARCHAR, session_id VARCHAR, parent_id VARCHAR, "
            "name VARCHAR, kind VARCHAR, model_id VARCHAR, provider VARCHAR, "
            "outcome VARCHAR, input_tokens VARCHAR, output_tokens VARCHAR, "
            "cost_usd VARCHAR, ttft_ms VARCHAR, duration_ms VARCHAR, error VARCHAR, "
            "attributes VARCHAR, started_at VARCHAR)"
        )
        con.execute(
            "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                "span-1",
                session_id,
                None,
                "generate_hints",
                "FLOW_METHOD",
                "openrouter:openai/gpt-4o",
                "openrouter",
                "success",
                "100",
                "20",
                "0.002",
                None,
                "150.5",
                None,
                '{"tool": "solve"}',
                "2026-06-01T10:00:00",
            ],
        )
        con.execute(
            "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                "span-2",
                other_session_id,
                None,
                "should_not_appear",
                "FLOW_METHOD",
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                "2026-06-01T10:00:00",
            ],
        )
        con.execute(f"COPY spans TO '{spans_path}' (FORMAT PARQUET)")
        await fake_object_store.put(
            archive_object_key("trace_spans", day),
            spans_path.read_bytes(),
            content_type="application/vnd.apache.parquet",
        )

        scores_path = Path(tmpdir) / "scores.parquet"
        con.execute(
            "CREATE TABLE scores (id VARCHAR, session_id VARCHAR, span_id VARCHAR, "
            "name VARCHAR, data_type VARCHAR, value_num VARCHAR, value_str VARCHAR, "
            "comment VARCHAR, created_at VARCHAR)"
        )
        con.execute(
            "INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                "score-1",
                session_id,
                "span-1",
                "tool_compliance",
                "NUMERIC",
                "1.0",
                None,
                None,
                "2026-06-01T10:00:01",
            ],
        )
        con.execute(f"COPY scores TO '{scores_path}' (FORMAT PARQUET)")
        await fake_object_store.put(
            archive_object_key("trace_scores", day),
            scores_path.read_bytes(),
            content_type="application/vnd.apache.parquet",
        )

    response = await client.get(f"/admin/sessions/{session_id}", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()

    assert len(body["spans"]) == 1
    span = body["spans"][0]
    assert span["id"] == "span-1"
    assert span["thread_id"] == "thread-1"
    assert span["input_tokens"] == 100
    assert span["output_tokens"] == 20
    assert span["cost_usd"] == pytest.approx(0.002)
    assert span["ttft_ms"] is None
    assert span["duration_ms"] == pytest.approx(150.5)
    assert span["attributes"] == {"tool": "solve"}

    assert len(body["scores"]) == 1
    score = body["scores"][0]
    assert score["id"] == "score-1"
    assert score["value_num"] == pytest.approx(1.0)
    assert score["value_str"] is None


async def test_list_sessions_includes_live_span_aggregates(
    client, admin_headers, db_session_factory
):
    session_id = await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)
    await _seed_span(
        db_session_factory,
        session_id=session_id,
        name="model_attempt",
        kind="MODEL_ATTEMPT",
        input_tokens=100,
        output_tokens=20,
        cost_usd=0.002,
    )
    await _seed_span(db_session_factory, session_id=session_id, name="chat_reply")

    response = await client.get("/admin/sessions", headers=admin_headers)
    assert response.status_code == 200
    item = response.json()["items"][0]
    assert item["span_count"] == 2
    assert item["total_cost_usd"] == pytest.approx(0.002)
    assert item["total_tokens"] == 120


async def test_list_sessions_session_with_no_spans_has_zero_count(
    client, admin_headers, db_session_factory
):
    await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)

    response = await client.get("/admin/sessions", headers=admin_headers)
    item = response.json()["items"][0]
    assert item["span_count"] == 0
    assert item["total_cost_usd"] is None
    assert item["total_tokens"] is None


async def test_get_missing_session_404s(client, admin_headers):
    response = await client.get("/admin/sessions/does-not-exist", headers=admin_headers)
    assert response.status_code == 404


async def test_get_session_requires_admin(client, auth_headers, db_session_factory):
    session_id = await _seed_session(db_session_factory)
    response = await client.get(f"/admin/sessions/{session_id}", headers=auth_headers)
    assert response.status_code == 403


async def test_list_spans_requires_admin(client, auth_headers):
    response = await client.get("/admin/spans", headers=auth_headers)
    assert response.status_code == 403


async def test_list_spans_returns_rows_flat_across_sessions(
    client, admin_headers, db_session_factory
):
    session_id = await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)
    await _seed_span(db_session_factory, session_id=session_id, name="chat_reply")

    response = await client.get("/admin/spans", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["has_more"] is False
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "chat_reply"
    assert body["items"][0]["session_id"] == session_id


async def test_list_spans_includes_thread_id_from_owning_session(
    client, admin_headers, db_session_factory
):
    session_id = await _seed_session(db_session_factory, thread_id="thread-abc")
    await _seed_span(db_session_factory, session_id=session_id, name="chat_reply")

    response = await client.get("/admin/spans", headers=admin_headers)
    body = response.json()
    assert body["items"][0]["thread_id"] == "thread-abc"


async def test_get_session_detail_stamps_thread_id_onto_each_span(
    client, admin_headers, db_session_factory
):
    session_id = await _seed_session(db_session_factory, thread_id="thread-xyz")
    await _seed_span(db_session_factory, session_id=session_id, name="chat_reply")

    response = await client.get(f"/admin/sessions/{session_id}", headers=admin_headers)
    body = response.json()
    assert body["spans"][0]["thread_id"] == "thread-xyz"


async def test_list_spans_filters_by_kind(client, admin_headers, db_session_factory):
    session_id = await _seed_session(db_session_factory)
    await _seed_span(
        db_session_factory, session_id=session_id, name="chat_reply", kind="FLOW_METHOD"
    )
    await _seed_span(db_session_factory, session_id=session_id, name="tool_call", kind="TOOL")

    response = await client.get("/admin/spans?kind=TOOL", headers=admin_headers)
    body = response.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "tool_call"
