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
that fans out further) — this module doesn't need to know which.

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


def send_alert(event: str, detail: dict[str, Any]) -> None:
    """POST `{event, detail, timestamp}` as JSON to `ALERT_WEBHOOK_URL`.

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
        "event": event,
        "detail": detail,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    try:
        response = httpx.post(url, json=payload, timeout=_TIMEOUT_SECONDS)
        response.raise_for_status()
    except Exception:
        logger.warning("alert webhook delivery failed for event %s", event, exc_info=True)
