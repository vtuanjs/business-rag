"""The single shared Hatchet client every task in this repo registers on
(ADR 0020) — the replacement for the old `celery_app.py`.

Why a module-level client rather than a lazy factory: `@hatchet.task(...)`
is a decorator, so every task module needs a live client *at import time*.
There is no seam at which a lazily-built one could be injected.

`_dev_token()` is this module's equivalent of the old Celery broker's
`"redis://localhost:6380/0"` fallback: an unset `HATCHET_CLIENT_TOKEN` means
"assume the engine `just up` starts". It has to be a *structurally valid*
JWT rather than a placeholder string because `ClientConfig` decodes the
token's claims to find the engine's address (a plain string raises `Token
must be a valid JWT` at import). Constructing a client never opens a
connection, so this keeps `import api.app` — and therefore the whole test
suite — working with no token, no engine and no network, exactly as
`.claude/rules/style-and-tests.md` requires.

It is not a working credential, though, and nothing pretends otherwise: the
worker process refuses to start without a real token
(`orchestrator.worker`), and a dispatch with no engine fails loudly at call
time the way Celery's would with no broker. Unlike `REDIS_URL` (an optional
cache), Hatchet is a hard requirement once anything is actually enqueued.
"""

import base64
import json
import logging

from hatchet_sdk import ClientConfig, Hatchet
from hatchet_sdk.config import ClientTLSConfig

from orchestrator.settings import get_hatchet_settings


def _b64(payload: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")


def _dev_token() -> str:
    """A syntactically valid, cryptographically meaningless JWT pointing at
    the local compose engine (addresses from `HatchetSettings`). Never
    accepted by a real engine — it only has to survive `ClientConfig`'s claim
    decoding so imports work offline."""
    settings = get_hatchet_settings()
    header = _b64({"alg": "HS256", "typ": "JWT"})
    claims = _b64(
        {
            "server_url": settings.hatchet_dev_server_url,
            "grpc_broadcast_address": settings.hatchet_dev_grpc_address,
            "sub": "local-dev",
        }
    )
    return f"{header}.{claims}.unsigned"


def has_real_token() -> bool:
    """Whether a real engine credential is configured. `orchestrator.worker`
    gates on this so a keyless dev/test process doesn't spawn a worker that
    can only ever fail to authenticate."""
    return bool(get_hatchet_settings().hatchet_client_token)


def instrument_otel(tracer_provider) -> None:
    """Attach Hatchet's OpenTelemetry instrumentor to `tracer_provider`
    (ADR 0021). Lives here, not in `observability`, so `hatchet_sdk` stays
    imported by this package alone (the same rule `ai_gateway` holds for
    provider SDKs) — `observability.otel` calls this and never touches the
    SDK itself.

    The instrumentor emits the task-lifecycle spans that become the trace
    root and stamps `hatchet.*` onto child spans, so `@observe` spans and
    `model_attempt` nest under the task automatically. Passes this client's
    own `config` (the instrumentor otherwise builds one, which needs a token).

    `enable_hatchet_otel_collector` (default on, `HatchetSettings`) controls
    whether those enriched child spans are *also* shipped to the Hatchet
    engine's own OTLP collector — which is what makes a chat turn's full
    waterfall appear under its run in the dashboard's Traces tab rather than
    the "engine-generated spans only" banner. It is independent of, and
    additive to, the separate Jaeger export in `observability.otel`
    (`OTEL_EXPORTER_OTLP_ENDPOINT`): a span can reach both collectors, since
    each is its own `BatchSpanProcessor` on the shared provider.

    No-op without a real token: no token means no engine, no worker, no task
    spans to instrument. Best-effort — a failure here must never break
    tracing setup, so usage/scores still record and Jaeger just loses the
    task-boundary spans."""
    if not has_real_token():
        return
    try:
        from hatchet_sdk.opentelemetry.instrumentor import HatchetInstrumentor

        HatchetInstrumentor(
            tracer_provider=tracer_provider,
            config=hatchet.config,
            enable_hatchet_otel_collector=get_hatchet_settings().hatchet_otel_collector_enabled,
        ).instrument()
    except Exception:  # noqa: BLE001 — tracing setup must never break the app
        logging.getLogger(__name__).exception(
            "failed to instrument hatchet; task-boundary spans unavailable"
        )


def _build_config() -> ClientConfig:
    settings = get_hatchet_settings()
    host_port = settings.hatchet_client_host_port
    return ClientConfig(
        token=settings.hatchet_client_token or _dev_token(),
        # Built explicitly (not from the HATCHET_CLIENT_TLS_ env prefix) since
        # this ClientConfig is constructed by hand, which bypasses the nested
        # config's own env loading. "none" matches the insecure local engine.
        tls_config=ClientTLSConfig(strategy=settings.hatchet_client_tls_strategy),
        # Reaps the action-listener subprocess on SIGTERM instead of draining
        # in-flight tasks first — see `HatchetSettings.hatchet_worker_force_shutdown`
        # for why the drain path leaks orphaned listeners under `just worker`.
        force_shutdown_on_shutdown_signal=settings.hatchet_worker_force_shutdown,
        # Only override when set — otherwise leave the address the token's
        # own claims carry, which is right everywhere except the compose
        # network (see HatchetSettings.hatchet_client_host_port).
        **({"host_port": host_port} if host_port else {}),
    )


hatchet = Hatchet(config=_build_config())
