"""Tests for the orchestration seam (`orchestrator/`, ADR 0020).

Everything here runs with no engine, no token and no network — the property
the rest of the suite depends on, since `api.app` and `orchestrator.__main__`
import task modules at import time. If constructing the client or registering
a task needed a live engine, the suite would need one.
"""

import pytest

from orchestrator import has_real_token, hatchet, run_worker
from orchestrator.client import _dev_token
from orchestrator.settings import HatchetSettings


class TestClient:
    def test_constructs_without_a_token(self):
        """The keyless-is-free contract: importing the client must not
        require `HATCHET_CLIENT_TOKEN`, or `import api.app` breaks offline."""
        assert hatchet is not None

    def test_dev_token_is_a_structurally_valid_jwt(self):
        """`ClientConfig` decodes the token's claims to find the engine
        address, so a plain placeholder string raises at import. Three
        dot-separated segments is what makes the fallback survive that."""
        assert len(_dev_token().split(".")) == 3

    def test_has_real_token_is_false_when_unset(self, monkeypatch):
        monkeypatch.setattr(
            "orchestrator.client.get_hatchet_settings",
            lambda: HatchetSettings(_env_file=None, hatchet_client_token=""),
        )
        assert has_real_token() is False

    def test_has_real_token_is_true_when_set(self, monkeypatch):
        monkeypatch.setattr(
            "orchestrator.client.get_hatchet_settings",
            lambda: HatchetSettings(_env_file=None, hatchet_client_token="a.b.c"),
        )
        assert has_real_token() is True


class TestRunWorker:
    def test_refuses_to_start_without_a_real_token(self, monkeypatch):
        """A keyless worker process could only retry-loop against an engine it
        can never authenticate to, so it must fail loudly instead."""
        monkeypatch.setattr("orchestrator.worker.has_real_token", lambda: False)
        with pytest.raises(RuntimeError, match="HATCHET_CLIENT_TOKEN"):
            run_worker([])

    def test_builds_and_starts_the_worker_with_a_token(self, monkeypatch):
        """With a token, `run_worker` builds a worker with the given tasks and
        calls the SDK's blocking `start()` — asserted against a fake so no
        real engine is needed."""
        monkeypatch.setattr("orchestrator.worker.has_real_token", lambda: True)
        calls = {}

        class _FakeWorker:
            def start(self):
                calls["started"] = True

        def _fake_worker(name, slots, workflows, lifespan=None):
            calls["name"] = name
            calls["workflows"] = list(workflows)
            calls["lifespan"] = lifespan
            return _FakeWorker()

        monkeypatch.setattr("orchestrator.worker.hatchet.worker", _fake_worker)

        run_worker(["task-a", "task-b"])

        assert calls["started"] is True
        assert calls["workflows"] == ["task-a", "task-b"]


class TestWorkerEntryComposition:
    def test_main_module_registers_every_task(self):
        """`orchestrator.__main__` is the worker's composition root — a task
        missing from `WORKER_TASKS` is registered with the engine but never
        executed. Pin the full set so a new task can't be silently dropped."""
        from orchestrator.__main__ import WORKER_TASKS

        names = {t.name for t in WORKER_TASKS}
        assert names == {
            "chat-turn",
            "ingest-file",
            "eval-case",
            "retrieval-eval-run",
            "finetune-job",
            "feedback-harvest",
            "canary-check",
            "daily-stats",
            "drift-detection",
        }

    async def test_lifespan_installs_the_postgres_checkpointer(self, monkeypatch):
        """The worker process *runs* the chat turn, so its lifespan must swap
        the import-time `InMemorySaver` for the Postgres-backed checkpointer —
        otherwise a turn's messages checkpoint into worker RAM and never reach
        the `checkpoints` table the API serves the sidebar/history from (the
        Hatchet-migration regression: ADR 0020 moved the worker out of uvicorn,
        so it no longer inherits `api.app`'s lifespan swap). The pool is closed
        on shutdown."""
        from orchestrator import __main__ as worker_main

        calls: list[str] = []

        class FakePool:
            async def close(self):
                calls.append("pool_close")

        async def fake_prewarm():
            calls.append("prewarm")
            return True

        async def fake_install():
            calls.append("install_checkpointer")
            return FakePool()

        async def fake_resync():
            calls.append("resync")

        monkeypatch.setattr(worker_main, "prewarm_embeddings", fake_prewarm)
        monkeypatch.setattr(worker_main, "install_postgres_checkpointer", fake_install)
        monkeypatch.setattr(worker_main, "resync_finetuned_models", fake_resync)

        gen = worker_main._lifespan()
        await gen.__anext__()
        assert "install_checkpointer" in calls
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
        assert calls[-1] == "pool_close"


class TestForceShutdown:
    """`force_shutdown_on_shutdown_signal` decides whether SIGTERM reaps the
    SDK's action-listener subprocess or drains in-flight tasks first. Draining
    is what leaks orphaned listeners under `just worker`'s watchfiles reload
    (see `HatchetSettings.hatchet_worker_force_shutdown`), so the wiring from
    env to `ClientConfig` is worth pinning."""

    def test_defaults_to_graceful_drain(self):
        settings = HatchetSettings(_env_file=None)
        assert settings.hatchet_worker_force_shutdown is False

    def test_env_enables_force_shutdown(self, monkeypatch):
        monkeypatch.setenv("HATCHET_WORKER_FORCE_SHUTDOWN", "true")
        settings = HatchetSettings(_env_file=None)
        assert settings.hatchet_worker_force_shutdown is True

    def test_setting_reaches_client_config(self, monkeypatch):
        from orchestrator import client, settings as orch_settings

        for value in (True, False):
            orch_settings.get_hatchet_settings.cache_clear()
            monkeypatch.setenv("HATCHET_WORKER_FORCE_SHUTDOWN", "true" if value else "false")
            config = client._build_config()
            assert config.force_shutdown_on_shutdown_signal is value
        orch_settings.get_hatchet_settings.cache_clear()
