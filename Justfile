set dotenv-load := true

default:
    @just --list

# Install/sync everything: mise-managed tools + Python deps + web deps.
# All optional extras are synced together so every provider chain/module is
# importable out of the box, instead of surfacing a missing-package error
# only when a specific provider's model is first reached at runtime.
init:
    mise install
    cd web && npm install

# Start postgres/rustfs/redis + the Hatchet engine, then background the
# Hatchet worker (`python -m orchestrator`) off the host checkout — the V1
# worker runs as its own process, not embedded in the app (ADR 0020), so it
# runs alongside `just dev` the way the Celery worker used to. First run needs
# `just hatchet-token` to mint HATCHET_CLIENT_TOKEN into .env, or the worker
# refuses to start.
up:
    #!/usr/bin/env bash
    set -euo pipefail
    docker compose -f local/docker-compose.yml up -d
    mkdir -p logs
    pid_file=/tmp/business-rag-worker.pid
    if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
        echo "hatchet worker already running (pid $(cat "$pid_file"))"
        exit 0
    fi
    # Invoke the venv's python directly (not `uv run`) so `$!` captures the
    # actual worker process, not a wrapper `just down` would leave orphaned.
    .venv/bin/python -m orchestrator > logs/worker.log 2>&1 &
    echo $! > "$pid_file"
    disown

# Stop postgres/rustfs/redis + the Hatchet engine, and the worker `just up`
# backgrounded.
down:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -f /tmp/business-rag-worker.pid ]]; then
        kill "$(cat /tmp/business-rag-worker.pid)" 2>/dev/null || true
        rm -f /tmp/business-rag-worker.pid
    fi
    docker compose -f local/docker-compose.yml down

# Run the Hatchet worker in the foreground — `just up` already backgrounds
# one; use this to restart it standalone (e.g. after a crash) or to watch its
# logs live. Needs `just up` running + HATCHET_CLIENT_TOKEN set.
worker:
    uv run python -m orchestrator

# Mint a Hatchet API token for the default tenant and print it. Paste the
# result into .env as HATCHET_CLIENT_TOKEN (then `just encrypt-env`) — the
# token's claims carry the engine address, so the client needs no other
# config. Dashboard: http://localhost:8888 (admin@example.com / Admin123!!).
hatchet-token:
    docker compose -f local/docker-compose.yml exec hatchet \
        /hatchet-admin token create --config /config --tenant-id 707d0855-80ab-4e1f-a156-f1c4546cbf52

# Build and start the containerized app (backend + web, on top of infra
# above) via the "app" profile in local/docker-compose.yml — a production-
# shaped run (no --reload, separate backend/web images) instead of `just
# dev` running straight off the host checkout.
up-app:
    docker compose -f local/docker-compose.yml --profile app up -d --build

# Stop the containerized app + infra
down-app:
    docker compose -f local/docker-compose.yml --profile app down

# Start the self-hosted observability stack (badger-backed Jaeger for traces,
# plus Prometheus + Loki + Alloy + Grafana — see local/docker-compose.yml's
# "obs" profile) alongside whatever `just up`/`just up-app` already has
# running. All persist across restarts via named volumes. Opt-in: routine
# debugging is already covered by /admin's own session/span waterfall, so only
# bring this up when you want Jaeger's flame-graph/search UI or Grafana's log
# dashboards. Grafana on :8001 (anonymous admin), Alloy on :12345, Prometheus
# on :9090, Loki on :3100. Set OTEL_TRACING_ENABLED=1 and
# OTEL_EXPORTER_OTLP_ENDPOINT in .env to actually ship spans to Jaeger (see
# .env.example) — this recipe only starts the containers. Logs flow to Loki
# automatically: Alloy tails the repo-root logs/app.log that `just dev` writes.
up-obs:
    docker compose -f local/docker-compose.yml --profile obs up -d

# Stop the observability stack (data persists in named volumes for next
# `up-obs`). Deliberately `stop`, not `--profile obs down` — `down` tears down
# the whole compose project (postgres/rustfs/redis included) regardless of
# --profile, since profile filtering only applies to `up`.
down-obs:
    docker compose -f local/docker-compose.yml stop jaeger jaeger-init prometheus loki alloy grafana

# Apply pending Alembic migrations (user accounts, chat thread ownership).
# Re-sources `.env` with auto-export so it wins over any stale DATABASE_URL
# lingering in the shell — `just`'s dotenv-load does NOT override an
# already-exported var, and pydantic-settings prefers a real env var over the
# `.env` file, so without this a stale export silently points alembic at the
# wrong database.
db-migrate:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f .env ] && { set -a; . ./.env; set +a; }
    uv run alembic upgrade head

# Autogenerate a new Alembic migration from model changes in storages.postgres.models
db-makemigration message:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f .env ] && { set -a; . ./.env; set +a; }
    uv run alembic revision --autogenerate -m "{{message}}"

# Two-phase trace_spans/trace_scores archival (ADR 0010): export partitions
# Computes yesterday's `daily_stats` rollup (input/output tokens, cost,
# threads/sessions created, per-model breakdown) plus any backfillable day
# in the trailing window that's missing a completed job_checkpoints row.
# The app's embedded Hatchet worker already runs this daily at 00:00 UTC via
# a cron task, and api.app's lifespan runs a catch-up check at startup; this
# recipe is a manual one-off (forcing a run, or when running infra-only via
# `just up` with no backend process at all). Needs Postgres (`just up`).
daily-stats:
    uv run python -m observability.daily_stats_cli

# Computes yesterday's drift report (recent-vs-baseline window comparison of
# retrieval confidence, tool compliance, error rate, latency, cost, and
# thumbs-down rate) and alerts on any breach (ADR 0016). Same claim/catch-up
# mechanism as daily-stats; the app's embedded Hatchet worker runs it daily.
# Manual one-off. Needs Postgres (`just up`).
drift:
    uv run python -m observability.drift_cli

# Harvests curated training examples from thumbs feedback + passed eval cases
# into the training_examples review queue (ADR 0015). Idempotent. The app's
# embedded Hatchet worker runs it daily; manual one-off here. Needs Postgres.
harvest-feedback:
    uv run python -m feedback

# Evaluates every RUNNING canary experiment once and promotes/rolls-back per
# its guardrails (ADR 0014). The app's embedded Hatchet worker runs it every
# 15 min; manual one-off here. Needs Postgres (`just up`).
canary-check:
    uv run python -m experiments

# Apply pending seed data (db/seed/*.sql) via goose, tracked in its own
# goose_seed_revisions table — independent from Alembic's schema migrations,
# same split as apps/*/sql/seed in the bazel monorepo.
seed:
    #!/usr/bin/env bash
    set -euo pipefail
    url="${DATABASE_URL:-postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5433/ai_tutor}"
    dsn="postgres://${url#*://}"
    [[ "$dsn" == *"?"* ]] || dsn="${dsn}?sslmode=disable"
    GOOSE_TABLE=goose_seed_revisions goose -dir db/seed postgres "$dsn" up

# Roll back the most recently applied seed file
seed-down:
    #!/usr/bin/env bash
    set -euo pipefail
    url="${DATABASE_URL:-postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5433/ai_tutor}"
    dsn="postgres://${url#*://}"
    [[ "$dsn" == *"?"* ]] || dsn="${dsn}?sslmode=disable"
    GOOSE_TABLE=goose_seed_revisions goose -dir db/seed postgres "$dsn" down

# Scaffold a new sequential seed file in db/seed/
db-makeseed name:
    goose -dir db/seed -s create {{name}} sql

# Run the FastAPI app on :3000 (--reload)
dev:
    just db-migrate
    just seed
    just sync-extra
    just sync-tools
    just sync-criteria
    just sync-evals
    just sync-prompts
    uv run uvicorn api.app:app --reload --port 3000

# Vite dev server for the React+antd web UI on :8000 (hot reload; calls the
# backend on :3000 directly — run `just dev` alongside)
web-dev:
    cd web && npm run dev

# Build the web UI into web/dist (used by CI/local build checks — the "app"
# profile's web image builds it independently, see web/Dockerfile)
web-build:
    cd web && npm run build

# ESLint over the web UI (flat config, web/eslint.config.js) — catches things
# tsc's `noEmit` type-check alone won't (unused vars/params, hook deps, ...)
web-lint:
    cd web && npm run lint

# Browser tests for the web UI (Playwright; all backend calls are mocked —
# no FastAPI app or model needs to be running)
web-test:
    cd web && npx playwright test

# Run the test suite
test:
    uv run pytest

# Run the golden-set evals against the live stack (real models; empty .env = local Ollama)
# Pass model="provider:model" to pin every task to one model with no fallback chain
# (isolating whether that specific model is good/bad, not the fallback chain).
# Pass judge_model="provider:model" to also override the judge's model.
# Pass case="id1,id2" to run only those golden-set case ids instead of the whole set.
# Cases run concurrently (default 5, env EVAL_CONCURRENCY to override).
# LLM_MAX_RETRIES/CIRCUIT_FAILURE_THRESHOLD default to fast-fallback (0 retries,
# open after 1 failure) so a rate-limited/slow model in the chain doesn't burn
# minutes per case before falling through — override either env var to get the
# app's normal production-tuned retry/circuit behavior instead.
eval model="" judge_model="" case="":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-0}" \
        CIRCUIT_FAILURE_THRESHOLD="${CIRCUIT_FAILURE_THRESHOLD:-1}" \
        EVAL_MODEL="{{model}}" EVAL_JUDGE_MODEL="{{judge_model}}" EVAL_CASE="{{case}}" \
        uv run python -m evals

# Retrieval-quality eval (ADR 0017): run a labelled query set through the real
# retrieval pipeline (dense+sparse+graph, fused+reranked) and report
# recall@k / precision@k / hit@k / MRR / nDCG (evals.retrieval). Needs a running
# corpus (just up + db-migrate + ingested docs) and a dataset file of
# {id, query, relevant_chunk_ids} cases (YAML/JSON) — see
# data/evals/retrieval/example.yaml. Toggle GRAPH_RETRIEVAL_ENABLED /
# QUERY_EXPANSION_ENABLED etc. between runs to measure a change's effect.
eval-retrieval dataset:
    #!/usr/bin/env bash
    set -euo pipefail
    # Re-source .env with auto-export so it wins over a stale DATABASE_URL
    # lingering in the shell (same trap db-migrate guards against). Without
    # this, every retrieval channel fails to reach Postgres, the harness
    # swallows the per-channel errors, and the run reports 0.000 across every
    # metric — an infra failure that reads exactly like terrible retrieval.
    [ -f .env ] && { set -a; . ./.env; set +a; }
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m evals.retrieval "{{dataset}}"

# Stress-test one domain's tool domain against the live model chain — run
# this whenever you add a tool that could plausibly be confused with an
# existing one in the same domain (see evals.tool_domain_check).
# Pass expect="substring" to assert the answer, tries="N" to repeat (default 5).
# e.g. just check-tool-domain chemistry "pH of hydrogen ion concentration 1e-3" expect="3"
check-tool-domain domain question expect="" tries="5":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m evals.tool_domain_check "{{domain}}" "{{question}}" \
        {{ if expect != "" { "--expect=" + expect } else { "" } }} --tries "{{tries}}"

sync-extra:
    uv sync --extra anthropic --extra google --extra mistral

# Rebuild both routing catalogs from the in-code registry/taxonomy: the
# Rebuild the tool-router catalogs + their exemplar retrieval indexes
# (ai_tool_exemplars / ai_tool_domain_exemplars) from the in-code
# registry/taxonomy + TOOL_EXEMPLARS/DOMAIN_EXEMPLARS — embeds each example
# query and upserts, pruning removed tools/domains. Skips re-embedding any
# tool or domain (independently) whose content hash — name/description/schema/
# exemplars — is unchanged since the last sync; no version to bump,
# force="true" rebuilds all. Needs Postgres (just up + db-migrate) + embeddings.
# Runs the embedding model offline (HF_HUB_OFFLINE=1) to skip Hub cache-validation
# round-trips; on a fresh machine that hasn't downloaded the weights yet, force the
# one-time download with `HF_HUB_OFFLINE=0 just sync-tools`.
sync-tools force="false":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m tools.catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# Ingest one local document (PDF, DOCX, ...) into the knowledge base: parse
# (Docling) -> chunk -> contextualize -> embed -> upsert (ingestion.sync).
# Needs Postgres (just up + db-migrate) + embeddings, same offline-model
# rationale as sync-tools.
ingest path title="" collection="":
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
        uv run python -m ingestion.cli "{{ path }}" \
        {{ if title != "" { "--title " + title } else { "" } }} \
        {{ if collection != "" { "--collection " + collection } else { "" } }}

# Rebuild the DB eval catalog (eval_suites/eval_cases) from the in-code golden
# set (evals.runner.GOLDEN_SET) — lets an admin see/run it from
# /admin without importing Python. No embedding step (eval cases aren't
# retrieved by similarity), so unlike sync-tools this only needs Postgres,
# not the embedding model. Skip is whole-suite (content hash of the full
# set); force="true" always rewrites.
sync-evals force="false":
    uv run python -m evals.catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# Rebuild the DB prompt catalog (prompts) from the in-code prompt files
# (data/prompts/*.yaml) — lets a future admin UI browse the catalog without
# reading the repo. The YAML files stay the runtime source of truth
# (prompts.loader); this table is a mirror, never read back into a live
# call. No embedding step, so like sync-evals this only needs Postgres.
# Skip is per-prompt (content hash of description+text); force="true"
# always rewrites.
sync-prompts force="false":
    uv run python -m prompts.catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# Rebuild the DB criteria catalog (criteria) from the in-code criteria
# vocabulary (evals.runner.Criterion + JUDGE_RUBRICS/
# CODE_CRITERION_DESCRIPTIONS/CRITERION_THRESHOLDS) — lets /admin list every
# criterion with its description/threshold without importing Python. Code
# stays the runtime source of truth (a criterion still only actually scores
# through CODE_CRITERIA/JUDGE_RUBRICS); this table is a mirror, never read
# back into a live call. No embedding step, so like sync-prompts this only
# needs Postgres. Skip is per-criterion (content hash of case_type+
# description+threshold); force="true" always rewrites.
sync-criteria force="false":
    uv run python -m evals.criteria_catalog \
        {{ if force =~ "true" { "--force" } else { "" } }}

# List escalations with no tool covering them yet (tools.escalation.admin).
list-escalations tool_domain="" limit="50":
    uv run python -m tools.escalation.admin list \
        {{ if tool_domain != "" { "--tool-domain=" + tool_domain } else { "" } }} --limit "{{limit}}"

# Mark an escalation as covered by a real tool now — excludes it from the
# semantic-reuse cache immediately; the row stays as history unless deleted.
promote-escalation id:
    uv run python -m tools.escalation.admin promote "{{id}}"

# Permanently delete an escalation row.
delete-escalation id:
    uv run python -m tools.escalation.admin delete "{{id}}"

# Live smoke check: one real gateway call (hits OpenRouter with your .env key —
# costs a fraction of a cent). NOT part of `just test`, which is fully mocked.
llm-smoke message="Reply with exactly: pong":
    #!/usr/bin/env bash
    set -euo pipefail
    uv run python -c "
    import asyncio
    from ai_gateway.gateway import AIGateway
    from ai_gateway.settings import get_settings

    async def main():
        s = get_settings()
        print('base_url =', s.openai_base_url or '(default openai)')
        gw = AIGateway(settings=s)
        out = await gw.chat('{{message}}', model_chain=s.default_model_chain)
        print('model    =', out.response_metadata.get('model_name'))
        print('reply    =', out.content)

    asyncio.run(main())
    "

# Lint the codebase
lint:
    uv run ruff check .

# Auto-fix lint issues and format
fmt:
    uv run ruff check --fix .
    uv run ruff format .

# ─── Secrets (SOPS) ───────────────────────────────────────────────────────────

# Decrypt .env.enc -> .env
decrypt-env:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -f .env.enc ]] || { echo "Error: .env.enc not found"; exit 1; }
    mise exec -- sops --decrypt --input-type dotenv --output-type dotenv .env.enc > .env
    echo "Generated .env"

# Encrypt .env -> .env.enc (uses .sops.yaml for key selection)
encrypt-env:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -f .env ]] || { echo "Error: .env not found"; exit 1; }
    cp .env .env.enc
    mise exec -- sops --encrypt --in-place --input-type dotenv --output-type dotenv .env.enc
    echo "Generated .env.enc"

# Edit .env.enc in $EDITOR and re-decrypt to .env afterwards
edit-env:
    mise exec -- sops --input-type dotenv --output-type dotenv .env.enc
    just decrypt-env

# Re-encrypt .env.enc with the current recipients in .sops.yaml.
# Run this after adding or removing an age key from .sops.yaml.
# Requires a private key that can decrypt the file today.
update-sops-keys:
    mise exec -- sops updatekeys --yes --input-type dotenv .env.enc
