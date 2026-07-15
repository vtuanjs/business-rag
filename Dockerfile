# Production backend image: installs locked Python deps and runs the
# FastAPI app (api.app) with uvicorn on :3000 — no --reload, no
# dev/test dependency groups. The web UI is a separate image (see
# web/Dockerfile) that calls this one directly (no proxy) — see
# local/docker-compose.yml's "app" profile. Not used by `just dev`, which
# runs straight off the host checkout for hot reload.

# --- install locked deps into a venv -------------------------------------
FROM python:3.12-slim AS python-deps

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
RUN uv sync --frozen --no-dev

# --- runtime --------------------------------------------------------------
FROM python:3.12-slim AS runtime

# libpq5: psycopg (plain, not psycopg[binary]) links against libpq at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=python-deps /app/.venv /app/.venv
COPY --from=python-deps /app/src /app/src
COPY pyproject.toml ./
# data/prompts/*.yaml is the runtime source of truth for system prompts
# (src/prompts/loader.py resolves it relative to the repo root) — must ship
# alongside src/, not just be synced into Postgres.
COPY data/prompts ./data/prompts

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN mkdir -p /app/logs && chown -R app:app /app
USER app

EXPOSE 3000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "3000", "--workers", "4"]
