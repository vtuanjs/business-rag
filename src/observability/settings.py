"""Observability config (OTel tracing/scoring), loaded from env / .env files.

Its own settings module so `observability` stays a standalone package — the
same rule `ai_gateway`/`auth`/`storages` follow, each owning a settings class
rather than reaching into `os.environ` at the call site. This is the one
place the OTel knobs are declared and typed; `observability.otel` reads them
through `get_observability_settings()`.

Env precedence is the app-wide one (`env_file=(".env", ".env.local")` plus
pydantic's own ordering): shell/Docker env > `.env.local` > `.env` > the
defaults declared here. Explicit constructor args still win above all, which
is how the test suite reads only the process env (`_env_file=None`, wired in
`tests/conftest.py`) so a developer's real `.env` never switches tracing on
mid-test.

Nothing here forces tracing on — `otel_tracing_enabled` defaults to `False`,
preserving the keyless-is-free/offline contract (`observability.otel`).
"""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The app-wide env-source order. A bare literal per settings class rather than
# a shared base, because the architecture forbids cross-package imports and
# `pkg/` may not depend on pydantic — so each standalone package repeats this.
ENV_FILES = (".env", ".env.local")

# The one place each OTel default lives (a field default is config, not a
# hardcoded value buried in logic). `otel.py` sources them from here.
DEFAULT_OTEL_SERVICE_NAME = "business-rag"
DEFAULT_OTEL_SAMPLE_RATE = 0.1


class ObservabilitySettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Master switch: keyless-is-free. Unset ⇒ every tracing entry point is a
    # no-op, so the suite and local dev run fully offline (env: OTEL_TRACING_ENABLED).
    otel_tracing_enabled: bool = False
    # `service.name` on the exported resource — what Jaeger's service dropdown
    # shows (env: OTEL_SERVICE_NAME). Previously hardcoded, which silently
    # ignored this env var.
    otel_service_name: str = DEFAULT_OTEL_SERVICE_NAME
    # Fraction of *traces* exported to Jaeger/OTLP, in [0.0, 1.0], per-trace so
    # a whole waterfall is kept or dropped together. Applies to the OTLP export
    # only — llm_usage/trace_scores stay 100% (ADR 0021) (env: OTEL_SAMPLE_RATE).
    otel_sample_rate: float = DEFAULT_OTEL_SAMPLE_RATE
    # OTLP/HTTP collector endpoint (Jaeger's receiver). Unset ⇒ no OTLP export,
    # Postgres usage/scores unaffected (env: OTEL_EXPORTER_OTLP_ENDPOINT).
    otel_exporter_otlp_endpoint: str | None = None
    # On-call paging webhook (env: ALERT_WEBHOOK_URL). REQUIRED, but an empty
    # value is allowed and means "no alerting" — the point is that the choice
    # is explicit. A missing var used to silently route every circuit-breaker
    # trip and failed eval run nowhere; now a server that forgot it fails at
    # startup instead.
    alert_webhook_url: str

    @field_validator("otel_sample_rate", mode="before")
    @classmethod
    def _clamp_sample_rate(cls, value: object) -> float:
        """Fail-open, matching the old `_otel_sample_rate`: an unparsable value
        falls back to the default; an out-of-range one clamps to [0.0, 1.0].
        A best-effort observability knob must never raise on a typo'd env."""
        try:
            rate = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return DEFAULT_OTEL_SAMPLE_RATE
        return min(max(rate, 0.0), 1.0)


@lru_cache
def get_observability_settings() -> ObservabilitySettings:
    """Process-wide, cached — the OTel knobs don't change under a running
    process, and `otel.py` consults this per span. Tests replace this callable
    with an uncached `_env_file=None` variant (`tests/conftest.py`) so they
    read only the process env, never the developer's real `.env`."""
    return ObservabilitySettings()
