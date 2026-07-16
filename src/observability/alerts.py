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

Same keyless-is-free contract as `observability.otel`'s `OTEL_TRACING_ENABLED`
and `storages.redis.settings.RedisSettings.url`: nothing is configured
unless `ALERT_WEBHOOK_URL` is set, so the test suite and local dev never make
a network call. Read directly via `os.environ` rather than a pydantic
`Settings`/`RagSettings` field — this package can't import either (both live
alongside the business-domain packages per `.claude/rules/architecture.md`'s
import-direction rule, which `observability` must not cross), and every
other cross-cutting env flag this package already reads
(`OTEL_TRACING_ENABLED`, `TRACE_ARCHIVE_RETENTION_DAYS`, ...) follows the
same plain-`os.environ` convention for exactly that reason.

`send_alert` is best-effort by design: a broken/misconfigured webhook (bad
URL, DNS failure, non-2xx response, timeout) is logged and swallowed, never
raised — alerting must never be the thing that breaks a circuit breaker trip
or an eval run's exit code.
"""

import logging
import os
from datetime import UTC, datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_ENV_FLAG = "ALERT_WEBHOOK_URL"
_TIMEOUT_SECONDS = 5.0


def _webhook_url() -> str | None:
    return os.environ.get(_ENV_FLAG) or None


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
