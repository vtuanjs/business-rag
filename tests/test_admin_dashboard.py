"""API tests for the `/admin` dashboard surface (`api.admin.get_dashboard_stats`):
the admin gate, the `range` window (1d/7d/30d), and the union of pre-computed
`daily_stats` historical rows with today's live `trace_spans`/`trace_sessions`/
`chat_thread_owners` aggregation. Rows are seeded directly through the shared
in-memory session, same pattern as `test_admin_traces.py`."""

from datetime import timedelta

import pytest

from pkg.utils import naive_utcnow
from storages import TraceSessionKind
from tests.factories import make_daily_stat, make_trace_session, make_trace_span

TODAY = naive_utcnow().date()


async def _seed_daily_stat(session_factory, **overrides):
    async with session_factory() as session:
        row = make_daily_stat(**overrides)
        session.add(row)
        await session.commit()
        return row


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


async def test_dashboard_stats_requires_admin(client, auth_headers):
    response = await client.get("/admin/stats", headers=auth_headers)
    assert response.status_code == 403


async def test_dashboard_stats_requires_authentication(client):
    response = await client.get("/admin/stats")
    assert response.status_code == 401


async def test_dashboard_stats_defaults_to_7d_and_always_includes_today(client, admin_headers):
    response = await client.get("/admin/stats", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["range_days"] == 7
    assert len(body["days"]) == 7
    assert body["days"][-1]["date"] == TODAY.strftime("%Y%m%d")


async def test_dashboard_stats_1d_has_no_historical_days(client, admin_headers, db_session_factory):
    # A historical row for yesterday must not leak into a 1d window.
    yesterday = TODAY - timedelta(days=1)
    await _seed_daily_stat(db_session_factory, date=yesterday.strftime("%Y%m%d"))

    response = await client.get("/admin/stats?range=1d", headers=admin_headers)
    body = response.json()
    assert body["range_days"] == 1
    assert len(body["days"]) == 1
    assert body["days"][0]["date"] == TODAY.strftime("%Y%m%d")


async def test_dashboard_stats_unions_historical_daily_stats_with_live_today(
    client, admin_headers, db_session_factory
):
    yesterday = TODAY - timedelta(days=1)
    await _seed_daily_stat(
        db_session_factory,
        date=yesterday.strftime("%Y%m%d"),
        total_input_tokens=100,
        total_output_tokens=50,
        total_cost_usd=0.01,
        total_threads_created=2,
        total_sessions_created=3,
        models=[
            {
                "id": "openrouter:openai/gpt-4o",
                "provider": "openrouter",
                "model": "openai/gpt-4o",
                "input_tokens": 100,
                "output_tokens": 50,
                "cost_usd": 0.01,
            }
        ],
    )

    session_id = await _seed_session(db_session_factory, kind=TraceSessionKind.CHAT)
    await _seed_span(
        db_session_factory,
        session_id=session_id,
        name="model_attempt",
        kind="MODEL_ATTEMPT",
        model_id="openrouter:openai/gpt-4o",
        provider="openrouter",
        outcome="success",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.002,
    )

    response = await client.get("/admin/stats?range=7d", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()

    assert len(body["days"]) == 7
    yesterday_point = next(d for d in body["days"] if d["date"] == yesterday.strftime("%Y%m%d"))
    assert yesterday_point["total_input_tokens"] == 100
    assert yesterday_point["total_threads_created"] == 2

    today_point = body["days"][-1]
    assert today_point["date"] == TODAY.strftime("%Y%m%d")
    assert today_point["total_input_tokens"] == 10
    assert today_point["total_cost_usd"] == 0.002

    assert body["totals"]["total_input_tokens"] == 110
    assert body["totals"]["total_cost_usd"] == pytest.approx(0.012)

    assert len(body["models"]) == 1
    model = body["models"][0]
    assert model["id"] == "openrouter:openai/gpt-4o"
    assert model["input_tokens"] == 110
    assert model["output_tokens"] == 55
    assert model["cost_usd"] == pytest.approx(0.012)
    # The seeded historical `daily_stats` row predates success_calls/error_calls
    # and carries neither key — only today's live span (outcome="success")
    # contributes to the merged total.
    assert model["success_calls"] == 1
    assert model["error_calls"] == 0


async def test_dashboard_stats_30d_range(client, admin_headers):
    response = await client.get("/admin/stats?range=30d", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["range_days"] == 30
    assert len(body["days"]) == 30
