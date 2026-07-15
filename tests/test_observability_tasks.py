"""Unit test for `observability.tasks.run_trace_archive` — the Celery Beat
task wrapping `observability.scheduler.run_if_due`. Stubs `run_if_due`
itself (no real Postgres/RustFS in tests, same rule as the rest of the
suite) and just asserts the task calls through."""

from observability import tasks as tasks_module


async def test_run_trace_archive_calls_run_if_due(monkeypatch):
    calls = []

    async def _fake_run_if_due():
        calls.append("checked")
        return True

    monkeypatch.setattr(tasks_module, "run_if_due", _fake_run_if_due)

    tasks_module.run_trace_archive.run()

    assert calls == ["checked"]
