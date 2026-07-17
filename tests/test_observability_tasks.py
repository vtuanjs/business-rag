"""Unit tests for `observability.tasks` — the Hatchet cron tasks wrapping
`observability.scheduler`'s claim-then-complete entry points. Stubs the
schedulers themselves (no real Postgres in tests, same rule as the rest of
the suite) and asserts each task calls through.

Uses the SDK's own `aio_mock_run`, which runs a task body without an engine
— no network, no worker.

There is deliberately no trace-archive task to test any more: the archiver
is gone with `trace_spans` (ADR 0021 supersedes ADR 0010).
"""

from hatchet_sdk import EmptyModel

from observability import tasks as tasks_module


async def test_run_daily_stats_calls_scheduler(monkeypatch):
    calls = []

    async def _fake_run_daily_stats_if_due():
        calls.append("checked")
        return ["2026-07-16"]

    monkeypatch.setattr(tasks_module, "run_daily_stats_if_due", _fake_run_daily_stats_if_due)

    await tasks_module.run_daily_stats.aio_mock_run(EmptyModel())

    assert calls == ["checked"]


async def test_run_drift_detection_calls_scheduler(monkeypatch):
    calls = []

    async def _fake_run_drift_if_due():
        calls.append("checked")
        return True

    monkeypatch.setattr(tasks_module, "run_drift_if_due", _fake_run_drift_if_due)

    await tasks_module.run_drift_detection.aio_mock_run(EmptyModel())

    assert calls == ["checked"]
