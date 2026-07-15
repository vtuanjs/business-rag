"""API tests for the `/admin` escalation-review surface (`api.admin`):
the admin gate (403 for a plain user), listing with filters/pagination, get,
and the name/status update including the 404 and duplicate-name cases. Rows
are seeded directly through the shared in-memory session, same as the rest of
the DB-backed suite."""

import pytest
from sqlmodel import select

from storages import EscalationStatus, ToolEscalation
from tests.factories import make_tool_escalation


async def _seed_escalation(
    session_factory,
    *,
    question: str,
    status: EscalationStatus = EscalationStatus.NEW,
    source: str = "ai_tutor",
    name: str | None = None,
) -> str:
    async with session_factory() as session:
        row = make_tool_escalation(
            source=source,
            name=name,
            status=status,
            question=question,
            model_chain=["ollama:qwen3:4b"],
            thinking_budget_tokens=1024,
            reply_payload={"steps": ["s1"], "final_answer": "42"},
        )
        session.add(row)
        await session.commit()
        return row.id


async def test_list_escalations_requires_admin(client, auth_headers):
    response = await client.get("/admin/escalations", headers=auth_headers)
    assert response.status_code == 403


async def test_list_escalations_requires_authentication(client):
    response = await client.get("/admin/escalations")
    assert response.status_code == 401


async def test_list_escalations_returns_rows(client, admin_headers, db_session_factory):
    await _seed_escalation(db_session_factory, question="integrate x^2")
    response = await client.get("/admin/escalations", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["has_more"] is False
    assert [item["question"] for item in body["items"]] == ["integrate x^2"]
    assert body["items"][0]["status"] == "NEW"
    assert body["items"][0]["source"] == "ai_tutor"


async def test_list_escalations_filters_by_status(client, admin_headers, db_session_factory):
    await _seed_escalation(db_session_factory, question="new one", status=EscalationStatus.NEW)
    await _seed_escalation(db_session_factory, question="done one", status=EscalationStatus.DONE)
    response = await client.get("/admin/escalations?status=DONE", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert [item["question"] for item in body["items"]] == ["done one"]


async def test_list_escalations_paginates(client, admin_headers, db_session_factory):
    for i in range(3):
        await _seed_escalation(db_session_factory, question=f"q{i}")
    page1 = (await client.get("/admin/escalations?limit=2", headers=admin_headers)).json()
    assert page1["has_more"] is True
    assert len(page1["items"]) == 2
    page2 = (await client.get("/admin/escalations?limit=2&offset=2", headers=admin_headers)).json()
    assert page2["has_more"] is False
    assert len(page2["items"]) == 1


async def test_get_escalation_returns_detail(client, admin_headers, db_session_factory):
    escalation_id = await _seed_escalation(db_session_factory, question="detail me")
    response = await client.get(f"/admin/escalations/{escalation_id}", headers=admin_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == escalation_id
    assert body["reply_payload"] == {"steps": ["s1"], "final_answer": "42"}
    assert body["model_chain"] == ["ollama:qwen3:4b"]


async def test_get_missing_escalation_404s(client, admin_headers):
    response = await client.get("/admin/escalations/does-not-exist", headers=admin_headers)
    assert response.status_code == 404


async def test_update_escalation_sets_name_and_status(client, admin_headers, db_session_factory):
    escalation_id = await _seed_escalation(db_session_factory, question="update me")
    response = await client.patch(
        f"/admin/escalations/{escalation_id}",
        json={"name": "integration-by-parts", "status": "IN_PROGRESS"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "integration-by-parts"
    assert body["status"] == "IN_PROGRESS"

    async with db_session_factory() as session:
        row = (
            await session.exec(select(ToolEscalation).where(ToolEscalation.id == escalation_id))
        ).one()
        assert row.name == "integration-by-parts"
        assert row.status == EscalationStatus.IN_PROGRESS


async def test_update_escalation_can_set_skipped(client, admin_headers, db_session_factory):
    escalation_id = await _seed_escalation(db_session_factory, question="skip me")
    response = await client.patch(
        f"/admin/escalations/{escalation_id}",
        json={"status": "SKIPPED"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "SKIPPED"

    async with db_session_factory() as session:
        row = (
            await session.exec(select(ToolEscalation).where(ToolEscalation.id == escalation_id))
        ).one()
        assert row.status == EscalationStatus.SKIPPED


async def test_update_missing_escalation_404s(client, admin_headers):
    response = await client.patch(
        "/admin/escalations/nope", json={"status": "DONE"}, headers=admin_headers
    )
    assert response.status_code == 404


async def test_update_duplicate_name_409s(client, admin_headers, db_session_factory):
    first = await _seed_escalation(db_session_factory, question="a", name="taken")
    second = await _seed_escalation(db_session_factory, question="b")
    assert first  # first already owns the name
    response = await client.patch(
        f"/admin/escalations/{second}", json={"name": "taken"}, headers=admin_headers
    )
    assert response.status_code == 409


async def test_update_requires_admin(client, auth_headers, db_session_factory):
    escalation_id = await _seed_escalation(db_session_factory, question="guarded")
    response = await client.patch(
        f"/admin/escalations/{escalation_id}", json={"status": "DONE"}, headers=auth_headers
    )
    assert response.status_code == 403


@pytest.mark.parametrize("status_value", ["NEW", "IN_PROGRESS", "QA", "DONE"])
async def test_all_statuses_accepted(client, admin_headers, db_session_factory, status_value):
    escalation_id = await _seed_escalation(db_session_factory, question=f"q-{status_value}")
    response = await client.patch(
        f"/admin/escalations/{escalation_id}",
        json={"status": status_value},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json()["status"] == status_value
