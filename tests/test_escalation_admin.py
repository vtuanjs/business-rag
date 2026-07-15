"""Tests for the escalation maintenance CLI — the store is stubbed, no
real DB/network."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from tools.escalation import admin


class FakeEscalationStore:
    def __init__(self, pending=None, promote_hit=True, delete_hit=True):
        self.pending = pending or []
        self.promote_hit = promote_hit
        self.delete_hit = delete_hit
        self.promoted_ids: list[str] = []
        self.deleted_ids: list[str] = []
        self.list_calls: list[dict] = []

    async def list_pending(self, *, tool_domain=None, limit=50):
        self.list_calls.append({"tool_domain": tool_domain, "limit": limit})
        return self.pending

    async def mark_promoted(self, escalation_id):
        self.promoted_ids.append(escalation_id)
        if not self.promote_hit:
            return None
        return SimpleNamespace(id=escalation_id)

    async def delete(self, escalation_id):
        self.deleted_ids.append(escalation_id)
        return self.delete_hit


def _patch_store(monkeypatch, store):
    @asynccontextmanager
    async def _factory():
        yield store

    monkeypatch.setattr(admin, "get_escalation_store", _factory)


async def test_list_prints_pending_rows(monkeypatch, capsys):
    row = SimpleNamespace(
        id="abc",
        tool_domain="escalation",
        source="ai_tutor",
        name=None,
        status="NEW",
        created_at="2026-01-01",
        question="q",
        reply_schema="EscalationOutput",
        reply_payload={"final_answer": "42"},
    )
    store = FakeEscalationStore(pending=[row])
    _patch_store(monkeypatch, store)

    await admin._list(None, 50)

    out = capsys.readouterr().out
    assert "abc" in out
    assert "q" in out
    assert "42" in out
    assert store.list_calls == [{"tool_domain": None, "limit": 50}]


async def test_list_with_no_pending_rows(monkeypatch, capsys):
    _patch_store(monkeypatch, FakeEscalationStore(pending=[]))

    await admin._list("physics", 10)

    assert "No pending escalations." in capsys.readouterr().out


async def test_promote_marks_and_prints(monkeypatch, capsys):
    store = FakeEscalationStore(promote_hit=True)
    _patch_store(monkeypatch, store)

    await admin._promote("abc")

    assert store.promoted_ids == ["abc"]
    assert "Promoted" in capsys.readouterr().out


async def test_promote_unknown_id_exits_nonzero(monkeypatch, capsys):
    _patch_store(monkeypatch, FakeEscalationStore(promote_hit=False))

    with pytest.raises(SystemExit) as exc_info:
        await admin._promote("nope")

    assert exc_info.value.code == 1
    assert "No escalation found" in capsys.readouterr().out


async def test_delete_removes_and_prints(monkeypatch, capsys):
    store = FakeEscalationStore(delete_hit=True)
    _patch_store(monkeypatch, store)

    await admin._delete("abc")

    assert store.deleted_ids == ["abc"]
    assert "Deleted" in capsys.readouterr().out


async def test_delete_unknown_id_exits_nonzero(monkeypatch, capsys):
    _patch_store(monkeypatch, FakeEscalationStore(delete_hit=False))

    with pytest.raises(SystemExit) as exc_info:
        await admin._delete("nope")

    assert exc_info.value.code == 1
    assert "No escalation found" in capsys.readouterr().out
