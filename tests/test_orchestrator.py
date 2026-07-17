"""Tests for the orchestration seam (`orchestrator/`, ADR 0020).

Everything here runs with no engine, no token and no network, which is the
property the rest of the suite depends on: `api.app` imports every task
module at import time, so if constructing the client or registering a task
needed a live engine, the whole suite would need one.
"""

import asyncio

import pytest
from hatchet_sdk.worker.worker import Worker

from orchestrator import embedded_worker, has_real_token, hatchet
from orchestrator.client import _dev_token
from settings import HatchetSettings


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


class TestEmbeddedWorker:
    async def test_is_a_no_op_without_a_real_token(self, monkeypatch):
        """Without a credential the worker must not start — it could only
        retry-loop against an engine it can never authenticate to, and the
        test suite would spawn one per `api.app` lifespan."""
        monkeypatch.setattr("orchestrator.worker.has_real_token", lambda: False)
        started = []
        monkeypatch.setattr(
            "orchestrator.worker.hatchet",
            type("_H", (), {"worker": lambda *a, **k: started.append(1)})(),
        )

        async with embedded_worker([]):
            pass

        assert started == []

    async def test_starts_and_stops_on_the_callers_event_loop(self, monkeypatch):
        """The worker must run on the loop FastAPI already has — see
        `orchestrator.worker`'s docstring for why a second loop would break
        the process-cached asyncpg engine."""
        monkeypatch.setattr("orchestrator.worker.has_real_token", lambda: True)
        events = []
        loop = asyncio.get_running_loop()

        class _FakeWorker:
            def register_workflows(self, workflows):
                events.append(("registered", len(workflows)))

            async def _aio_start(self):
                events.append(("started", asyncio.get_running_loop() is loop))
                await asyncio.sleep(3600)

            async def exit_gracefully(self):
                events.append(("stopped", True))

        monkeypatch.setattr(
            "orchestrator.worker.hatchet",
            type("_H", (), {"worker": lambda *a, **k: _FakeWorker()})(),
        )

        async with embedded_worker(["task-a", "task-b"]):
            await asyncio.sleep(0)  # let the runner task get scheduled

        assert ("registered", 2) in events
        assert ("started", True) in events  # started on *this* loop, not a new one
        assert ("stopped", True) in events


class TestSdkContract:
    """`orchestrator.worker` drives the worker through `_aio_start()`, a
    private SDK method — the public `start()` insists on owning the event
    loop. These pin the assumption so an SDK upgrade fails here, loudly, in
    CI rather than at runtime in a lifespan."""

    def test_aio_start_still_exists(self):
        assert hasattr(Worker, "_aio_start"), (
            "hatchet-sdk removed Worker._aio_start — orchestrator.worker "
            "needs a new way to run on an existing event loop"
        )

    def test_public_start_still_refuses_a_running_loop(self):
        """If `start()` ever learns to accept a running loop, drop the
        private call and use it instead."""
        assert hasattr(Worker, "start")
        assert not hasattr(Worker, "async_start"), (
            "hatchet-sdk grew Worker.async_start — prefer it over the "
            "private _aio_start in orchestrator.worker"
        )

    async def test_setup_loop_raises_inside_a_running_loop(self):
        """The actual reason `start()` is unusable here, asserted rather
        than assumed."""
        worker = Worker.__new__(Worker)
        with pytest.raises(Exception, match="(?i)loop"):
            worker._setup_loop()
