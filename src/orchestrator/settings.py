"""Orchestrator connection + throttling config (ADR 0020).

Lives here — not in the app's `settings.py` — because it's owned by this
package: only `orchestrator` (and the chat task that runs on it) reads it, and
keeping it here is what lets `orchestrator` stay standalone/extractable
without a one-hop dependency on the business-domain `settings.py`. Self-
contained (pydantic only); env precedence is the app-wide one
(`env_file=(".env", ".env.local")`): shell/Docker env > .env.local > .env >
the defaults here.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class HatchetSettings(BaseSettings):
    """Orchestrator connection + throttling policy (ADR 0020). Read by
    `orchestrator/`, which is the only package that imports `hatchet_sdk`."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Minted by `just hatchet-token`. Empty falls back to a fabricated
    # local-dev token pointing at `just up`'s engine (see
    # `orchestrator.client`) purely so imports and the offline test suite
    # work with no engine; it is not a working credential, and the embedded
    # worker deliberately refuses to start without a real one rather than
    # retry-looping against an engine it can never authenticate to.
    hatchet_client_token: str = ""
    # Overrides the engine address carried in the token's own claims. Only
    # needed where the client can't reach the engine at the address the
    # engine broadcasts — e.g. the containerized backend under `just up-app`
    # (hatchet:7077 on the compose network, not the token's localhost:7077).
    hatchet_client_host_port: str = ""
    # gRPC TLS strategy: "none" (plaintext) matches the local hatchet-lite
    # engine, which runs insecure (`SERVER_GRPC_INSECURE`) — the default here
    # so `just up` works out of the box. A TLS-terminated production engine
    # sets this to "tls" via env.
    hatchet_client_tls_strategy: str = "none"
    # Engine gRPC + dashboard/API addresses baked into the fabricated local-dev
    # token (`orchestrator.client._dev_token`) when HATCHET_CLIENT_TOKEN is
    # unset. Only ever used offline — a real token carries its own address in
    # its claims — but kept in env so it tracks the compose engine
    # (`local/docker-compose.yml`'s hatchet-lite) rather than being hardcoded.
    hatchet_dev_grpc_address: str = "localhost:7077"
    hatchet_dev_server_url: str = "http://localhost:8888"
    # Chat turns one user may start per minute. The one-turn-at-a-time rule
    # is a separate, deliberately non-configurable concurrency key — 0 here
    # would be a kill switch, not a relaxation. Admin-triggered eval runs are
    # exempt from both (`evals.tasks`).
    hatchet_chat_rate_limit: int = 10
    # Whether `HatchetInstrumentor` also ships the app's custom spans
    # (`@observe` flow methods, `model_attempt`, tools, retrieval) to the
    # Hatchet engine's own OTLP collector, so they enrich the dashboard's
    # per-run Traces waterfall instead of it showing only engine-generated
    # spans. On by default — this is what makes a chat turn traceable in the
    # Hatchet UI. Independent of the separate Jaeger export
    # (`OTEL_EXPORTER_OTLP_ENDPOINT`): a span can go to both, one, or neither.
    hatchet_otel_collector_enabled: bool = True
    # Whether SIGTERM/SIGINT kills the worker immediately instead of draining
    # in-flight tasks. Off in production, where draining is what lets a deploy
    # finish the turns it already accepted. On under `just worker`, whose
    # `watchfiles` reload signals only the parent `python -m orchestrator`: a
    # graceful shutdown blocks on the in-flight task, watchfiles times out and
    # SIGKILLs the parent, and the SDK's `multiprocessing` action listener is
    # reparented to PID 1 still holding its gRPC stream. It then heartbeats
    # forever against a stream the engine deactivated, so the engine keeps
    # assigning it work that nothing executes — tasks sit RUNNING until their
    # timeout. Forcing the exit runs `Worker._terminate_processes()`, which
    # reaps the listener, so no reload can leak one. Safe for dev: Hatchet
    # reassigns the killed task to the new worker.
    hatchet_worker_force_shutdown: bool = False


@lru_cache
def get_hatchet_settings() -> HatchetSettings:
    return HatchetSettings()
