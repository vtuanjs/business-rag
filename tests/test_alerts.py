"""Tests for `observability.alerts` — the generic outbound alert webhook —
and the two call sites wired to it (`api.admin`'s circuit-breaker poll,
`evals/__main__.py`'s threshold-violation exit path)."""

import httpx
import pytest
from pydantic import ValidationError

from ai_gateway.circuit_breaker import BreakerDetail
from evals import __main__ as evals_main
from observability import alerts


class _FakeResponse:
    def __init__(self, status_code: int = 200):
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=self)


class TestSendAlert:
    def test_noop_when_explicitly_empty(self, monkeypatch):
        """Empty is the *explicit* "no alerting" value — the only way to turn
        paging off now that the setting is required."""
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "")
        calls = []
        monkeypatch.setattr(httpx, "post", lambda *a, **kw: calls.append((a, kw)))
        alerts.send_alert("circuit_breaker_open", {"model_id": "openai:gpt-4o-mini"})
        assert calls == []

    def test_missing_webhook_setting_raises(self, monkeypatch):
        """The whole point of making it required: a server that never set
        ALERT_WEBHOOK_URL fails loudly instead of paging silently into
        nowhere. Absent (not empty) ⇒ pydantic refuses to build the settings."""
        monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
        with pytest.raises(ValidationError):
            alerts.alerts_enabled()

    def test_alerts_enabled_reflects_env(self, monkeypatch):
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "")
        assert alerts.alerts_enabled() is False
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example.com/alert")
        assert alerts.alerts_enabled() is True

    def test_fires_post_with_expected_payload_shape(self, monkeypatch):
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example.com/alert")
        calls = []

        def fake_post(url, json=None, timeout=None):
            calls.append({"url": url, "json": json, "timeout": timeout})
            return _FakeResponse()

        monkeypatch.setattr(httpx, "post", fake_post)
        alerts.send_alert("eval_threshold_violation", {"violations": ["x: mean 0.1 below 0.5"]})

        assert len(calls) == 1
        call = calls[0]
        assert call["url"] == "https://hooks.example.com/alert"
        assert call["json"]["event"] == "eval_threshold_violation"
        assert call["json"]["detail"] == {"violations": ["x: mean 0.1 below 0.5"]}
        assert "timestamp" in call["json"]

    def test_payload_includes_slack_renderable_text(self, monkeypatch):
        """Slack (and similar) incoming webhooks require a top-level `text`
        key to render anything; `detail`/`event` alone would post but show
        nothing in the channel."""
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example.com/alert")
        calls = []

        def fake_post(url, json=None, timeout=None):
            calls.append(json)
            return _FakeResponse()

        monkeypatch.setattr(httpx, "post", fake_post)

        alerts.send_alert(
            "circuit_breaker_open",
            {"model_id": "openai:gpt-4o-mini", "failure_count": 5, "recovery_seconds": 30.0},
        )
        assert "openai:gpt-4o-mini" in calls[0]["text"]

        alerts.send_alert(
            "eval_threshold_violation",
            {"violations": ["stays_on_topic: mean 0.10 below 0.50"]},
        )
        assert "stays_on_topic: mean 0.10 below 0.50" in calls[1]["text"]

        alerts.send_alert("some_future_event", {"foo": "bar"})
        assert "some_future_event" in calls[2]["text"]

    def test_never_raises_on_http_error(self, monkeypatch):
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example.com/alert")

        def fake_post(*a, **kw):
            return _FakeResponse(status_code=500)

        monkeypatch.setattr(httpx, "post", fake_post)
        # Must not raise even though the mocked response is a 5xx.
        alerts.send_alert("circuit_breaker_open", {"model_id": "openai:gpt-4o-mini"})

    def test_never_raises_on_transport_error(self, monkeypatch):
        monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.example.com/alert")

        def fake_post(*a, **kw):
            raise httpx.ConnectError("no route to host")

        monkeypatch.setattr(httpx, "post", fake_post)
        # Must not raise even though the transport itself failed.
        alerts.send_alert("circuit_breaker_open", {"model_id": "openai:gpt-4o-mini"})


class TestCircuitBreakerAlertWiring:
    """`api.admin.list_circuit_breakers` fires `circuit_breaker_open` once
    per OPEN spell — first poll while open pages, repeat polls while still
    open don't, and a poll after recovery re-arms for the next trip."""

    def _detail(self, model_id: str, state: str) -> BreakerDetail:
        return BreakerDetail(
            model_id=model_id,
            state=state,
            failure_count=5,
            window_calls=10,
            failure_rate=0.5,
            opened_at=123.0 if state == "open" else None,
            recovery_seconds=30.0,
            retry_after_seconds=12.0 if state == "open" else None,
        )

    @pytest.fixture(autouse=True)
    def _reset_alert_memory(self):
        from api import admin

        admin._alerted_open_breakers.clear()
        yield
        admin._alerted_open_breakers.clear()

    def test_alerts_once_on_new_open_and_not_on_repeat_poll(self, monkeypatch):
        from api import admin

        calls = []
        monkeypatch.setattr(
            admin, "send_alert", lambda event, detail: calls.append((event, detail))
        )

        admin._alert_on_breaker_transitions([self._detail("openai:gpt-4o-mini", "open")])
        assert len(calls) == 1
        assert calls[0][0] == "circuit_breaker_open"
        assert calls[0][1]["model_id"] == "openai:gpt-4o-mini"

        # Still open on the next poll: no repeat alert.
        admin._alert_on_breaker_transitions([self._detail("openai:gpt-4o-mini", "open")])
        assert len(calls) == 1

    def test_rearms_after_recovery(self, monkeypatch):
        from api import admin

        calls = []
        monkeypatch.setattr(
            admin, "send_alert", lambda event, detail: calls.append((event, detail))
        )

        admin._alert_on_breaker_transitions([self._detail("openai:gpt-4o-mini", "open")])
        admin._alert_on_breaker_transitions([self._detail("openai:gpt-4o-mini", "closed")])
        admin._alert_on_breaker_transitions([self._detail("openai:gpt-4o-mini", "open")])
        assert len(calls) == 2

    def test_no_alert_for_non_open_states(self, monkeypatch):
        from api import admin

        calls = []
        monkeypatch.setattr(
            admin, "send_alert", lambda event, detail: calls.append((event, detail))
        )

        admin._alert_on_breaker_transitions(
            [
                self._detail("anthropic:claude-haiku-4-5", "closed"),
                self._detail("openrouter:openai/gpt-4o", "half_open"),
            ]
        )
        assert calls == []


class TestEvalThresholdAlertWiring:
    """`evals.__main__.main` fires `eval_threshold_violation` exactly when
    `check_thresholds` reports at least one violation, right before the
    non-zero `SystemExit`."""

    @pytest.fixture(autouse=True)
    def _stub_run(self, monkeypatch):
        async def fake_run_golden_set(cases, **kwargs):
            return []

        monkeypatch.setattr(evals_main, "run_golden_set", fake_run_golden_set)
        monkeypatch.setattr(evals_main, "summarize", lambda results: {})
        monkeypatch.delenv("EVAL_MODEL", raising=False)
        monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
        monkeypatch.delenv("EVAL_CASE", raising=False)

    def test_alerts_on_threshold_violation(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            evals_main,
            "check_thresholds",
            lambda means, thresholds: ["stays_on_topic: mean 0.10 below 0.50"],
        )
        monkeypatch.setattr(
            evals_main, "send_alert", lambda event, detail: calls.append((event, detail))
        )

        with pytest.raises(SystemExit) as exc_info:
            evals_main.main()

        assert exc_info.value.code == 1
        assert len(calls) == 1
        event, detail = calls[0]
        assert event == "eval_threshold_violation"
        assert detail["violations"] == ["stays_on_topic: mean 0.10 below 0.50"]

    def test_no_alert_when_thresholds_clear(self, monkeypatch):
        calls = []
        monkeypatch.setattr(evals_main, "check_thresholds", lambda means, thresholds: [])
        monkeypatch.setattr(
            evals_main, "send_alert", lambda event, detail: calls.append((event, detail))
        )

        with pytest.raises(SystemExit) as exc_info:
            evals_main.main()

        assert exc_info.value.code == 0
        assert calls == []
