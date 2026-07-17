"""Durable orchestration seam (ADR 0020) — the only package that imports
`hatchet_sdk`.

Same rule `ai_gateway` holds for provider SDKs: if you are typing
`from hatchet_sdk import ...` anywhere else, stop and import it from here
instead. Task modules (`evals.tasks`, `observability.tasks`, ...) declare
themselves with `@hatchet.task(...)` and type their handlers with the
`Context`/`EmptyModel` re-exported below, so swapping orchestrators — or
upgrading across an SDK's breaking change — is a change to this package
rather than to every package that happens to run background work.

Standalone/extractable like `ai_gateway`/`storages`/`observability`: it
imports no business-domain package. It does read `settings.py`, which is
this app's single declared home for env (`HatchetSettings`) — the same
one-hop-down dependency `ai_gateway.gateway`'s `storages.providers` import
already takes, and the reason `orchestrator.worker` takes its task list as
an argument rather than importing the task modules itself.
"""

from hatchet_sdk import (
    ConcurrencyExpression,
    ConcurrencyLimitStrategy,
    Context,
    EmptyModel,
    RateLimit,
    RateLimitDuration,
)

from orchestrator.client import has_real_token, hatchet, instrument_otel
from orchestrator.worker import embedded_worker

__all__ = [
    "ConcurrencyExpression",
    "ConcurrencyLimitStrategy",
    "Context",
    "EmptyModel",
    "RateLimit",
    "RateLimitDuration",
    "embedded_worker",
    "has_real_token",
    "hatchet",
    "instrument_otel",
]
