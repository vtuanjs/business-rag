"""Generic outbound alert webhook.

The dashboards-and-alerting gap (see `docs/checklist.json`'s LLMOps section)
is the notification *wiring*, not a lack of data or admin surface — cost/
latency/error data and the `/admin` panels reading it already exist
(`observability.otel`, `api.admin`); nothing pages anyone when something in
it crosses a line worth paging on. This module is that wiring, kept
deliberately generic: a plain JSON HTTP POST to a configurable URL, not a
Slack/PagerDuty SDK integration. Whoever owns `ALERT_WEBHOOK_URL` is free to
point it at an actual paging system (a Slack incoming webhook, an
Opsgenie/PagerDuty "generic webhook" integration, a serverless function
that fans out further) — this module doesn't need to know which. The
payload's top-level `text` field exists precisely so a Slack (or Google
Chat/Teams) incoming webhook — which requires a `text` key to render
anything — works out of the box with no relay/transform layer in between;
`event`/`detail`/`timestamp` remain for any consumer that wants the
structured form instead (or as well).

`ALERT_WEBHOOK_URL` is read through this package's own
`ObservabilitySettings` (`observability.settings`) — not the app's
`settings.py`, which `observability` must not import per
`.claude/rules/architecture.md`'s import-direction rule. It is a **required**
setting with no default, but an *empty* value is allowed and means "no
alerting": an unset var used to make every circuit-breaker trip and failed
eval run page silently into nowhere, so the choice is now explicit rather
than implicit. Empty ⇒ `send_alert` no-ops, so the test suite and local dev
still never make a network call.

`send_alert` is best-effort by design: a broken/misconfigured webhook (bad
URL, DNS failure, non-2xx response, timeout) is logged and swallowed, never
raised — alerting must never be the thing that breaks a circuit breaker trip
or an eval run's exit code.
"""

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from observability.settings import get_observability_settings

logger = logging.getLogger(__name__)

_ENV_FLAG = "ALERT_WEBHOOK_URL"
_TIMEOUT_SECONDS = 5.0


def _webhook_url() -> str | None:
    return get_observability_settings().alert_webhook_url or None


def alerts_enabled() -> bool:
    """Whether `ALERT_WEBHOOK_URL` is configured. Mirrors
    `observability.otel.tracing_enabled`'s shape for the same reason: lets a
    caller check the gate without duplicating the env var name."""
    return _webhook_url() is not None


def _slack_text(event: str, detail: dict[str, Any]) -> str:
    """One-line human-readable summary for the payload's `text` field.
    Named formatting for the two events this module's call sites actually
    fire today; any other/future event still gets a readable fallback
    instead of an empty message."""
    if event == "circuit_breaker_open":
        return (
            f":rotating_light: Circuit breaker OPEN for `{detail.get('model_id')}` "
            f"(failure_count={detail.get('failure_count')}, "
            f"recovery_seconds={detail.get('recovery_seconds')})"
        )
    if event == "eval_threshold_violation":
        violations = detail.get("violations") or []
        joined = "\n".join(f"- {v}" for v in violations)
        return f":x: Eval run below threshold:\n{joined}"
    return f":warning: {event}: {detail}"


def send_alert(event: str, detail: dict[str, Any]) -> None:
    """POST `{text, event, detail, timestamp}` as JSON to `ALERT_WEBHOOK_URL`.

    No-op (a debug log line) if the webhook isn't configured. Fire-and-
    forget otherwise: any failure is logged at `warning` and swallowed, so a
    dead/misconfigured webhook can never propagate into the caller's flow —
    the same "must never raise" guarantee `ai_gateway.tracing`'s tracer
    hooks and `observability.otel`'s `observe`/`score_current_trace` already
    hold for their own instrumentation.
    """
    url = _webhook_url()
    if url is None:
        logger.debug("alert %s suppressed: %s unset", event, _ENV_FLAG)
        return
    payload = {
        "text": _slack_text(event, detail),
        "event": event,
        "detail": detail,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    try:
        response = httpx.post(url, json=payload, timeout=_TIMEOUT_SECONDS)
        response.raise_for_status()
    except Exception:
        logger.warning("alert webhook delivery failed for event %s", event, exc_info=True)
