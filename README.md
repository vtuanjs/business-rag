# Business RAG

Business-knowledge RAG (retrieval-augmented generation) chatbot backend built on **LangGraph**, with a **multi-provider AI gateway** (circuit breaker + fallback chains). Upload documents (PDFs, reports, policies, ...); the backend parses/chunks/embeds them, and the chat agent answers questions grounded in that knowledge base via hybrid retrieval, with inline `[N]` citations. Cloud-first fallback order: OpenRouter → Hyperbolic → Groq → Cerebras → SambaNova → Mistral → Cloudflare → AnyAPI → Ollama Cloud → Alibaba → GitHub Models; Ollama is a free no-key fallback for local dev.

> **Design decisions** — the "why" behind non-obvious choices (provider ordering, tool routing, package boundaries, image storage, caching, auth, curated business-data access) lives in [`docs/adr/`](docs/adr/README.md). For working in the codebase with Claude Code, see [`CLAUDE.md`](CLAUDE.md).

## Architecture

```
FastAPI (src/api/app.py)  ← REST + SSE streaming
        │
LangGraph graph (src/agents/graph.py)  ← thin wrapper, one node
        │
Flows (agents/flows/)  ← multi-step LLM orchestration + bounded tool loop
        │                ├── Modules (src/modules/)      ← typed single-LLM-call units
        │                ├── Tools (src/tools/)          ← model-invokable capabilities
        │                ├── Retrieval (src/retrieval/)  ← dense + sparse + graph search, fusion, rerank
        │                └── Ingestion (src/ingestion/)  ← parse -> chunk -> enrich -> expand -> embed -> upsert
        │
AI Gateway (src/ai_gateway/)  ← multi-provider, circuit breaker, retry, fallback, model tiers, embeddings, reranking
        │
LLM providers (cloud-first fallback chains)
```

`src/ai_gateway`, `src/auth`, `src/storages`, and `src/middlewares` are separate top-level packages from the business-domain packages (`src/agents`, `src/evals`, `src/ingestion`, `src/retrieval`, `src/modules`, `src/tools`) — none of them depend on business-domain code, so each could be extracted/reused independently.

Layer rules:

- **Gateway** (`src/ai_gateway/`) — the only place that talks to provider SDKs (via LangChain `init_chat_model`) or loads local embedding/reranking models. Model IDs are `"<provider>:<model>"` strings. Every call gets: per-model **circuit breaker** (CLOSED → OPEN → HALF_OPEN), bounded **retry with exponential backoff** for transient errors, and a **fallback chain** across providers. Providers without an API key in `.env` are skipped automatically — with only `OLLAMA_API_KEY` set, every chain falls through to an Ollama Cloud free-tier model, so the whole stack is runnable for free before adding any provider keys.
- **Embeddings & reranking** (`src/ai_gateway/embeddings.py`/`reranking.py`) — in-process HuggingFace models (`langchain-huggingface`/`sentence-transformers`, core dependencies, no API key). Two separate embedding spaces: a 384-dim default chain for the tool/prompt/criteria catalogs, and a dedicated 1024-dim `BAAI/bge-m3` chain for RAG document/figure chunks. Reranking uses a `BAAI/bge-reranker-v2-m3` cross-encoder, run off the event loop in a thread pool and bounded by `RERANK_MAX_CONCURRENCY` — the pass is CPU-bound and costs tens of milliseconds per candidate, so running it inline would stall every concurrent request. The **worker** process pre-warms both models in its `lifespan` (and fails fast if the embedding model can't load — a silent degrade would break tool routing *and* document search for the process lifetime); the backend pre-warms neither, since as of ADR 0020 it runs no retrieval and no tool routing.
- **Model tiers & task weights** — each task (`TaskType`: `chat` | `judge` | `memory` | `router` | `contextualize` | `caption`) maps to a weight tier (`ModelTier`: `light` | `standard` | `heavy`) via `RagSettings.task_weights`; every fallback chain in the gateway lives in one place, `Settings.model_chains`, keyed by `ModelChainName`. `ai_gateway.weight_resolver.escalate_for_input_size` bumps a task one tier when its input exceeds `WEIGHT_ESCALATION_TOKEN_THRESHOLD`. All env-configurable (`MODEL_CHAINS`) — routing changes are config, not code.
- **Modules** (`src/modules/`) — smallest reusable LLM-call unit: a `BaseModule` subclass with typed Pydantic input/output and a `ModuleConfig` (model chain, temperature, system prompt). Modules never call a provider SDK directly, only `AIGateway.chat(...)` — no ad hoc `llm.invoke` anywhere else in the codebase.
- **Ingestion** (`src/ingestion/`) — Docling-based parse → chunk (structure-aware, hand-rolled overlap) → contextualize (one cheap LLM call per chunk, "contextual retrieval") → document expansion (Doc2Query, one cheap LLM call per chunk producing predicted user questions + synonyms folded into the embed input and full-text index but not the reranker/citations; default on, gated, ADR 0022) → figure extraction/captioning → entity/relation extraction (one cheap LLM call per chunk, GraphRAG-style, document-scoped; each entity is embedded and linked back to its source chunks so the graph feeds retrieval, ADR 0017) → embed → upsert, orchestrated by `ingestion.sync.sync_document_file`. Change detection runs at two granularities: a file-level content-hash skip, and — since a whole-file hash makes a one-paragraph correction cost as much as a fresh upload — a content-addressed cache of each per-chunk LLM pass's output (`chunk_artifacts`, keyed on the pass + its prompt's hash + the document title + the chunk text), so re-ingesting a corrected document only pays for the chunks that actually changed (ADR 0023). Any chunk-embedding failure aborts the whole file loudly (marks it `FAILED`) rather than persisting a partial index.
- **Retrieval** (`src/retrieval/`) — three channels run concurrently and fuse into one ranking: dense (embedding cosine distance) + sparse (Postgres full-text) + graph (match the query to nearest knowledge-graph entities, expand one hop over their relations — bridging same-named entities *across* documents so multi-hop chains can span uploads — and pull the chunks those entities came from; recall on multi-hop questions, ADR 0017; toggle with `GRAPH_RETRIEVAL_ENABLED` / `GRAPH_RETRIEVAL_CROSS_DOCUMENT`), combined by reciprocal rank fusion, then reranked by a cross-encoder. An optional **query-transformation** step (multi-query rewrite + HyDE, `QUERY_EXPANSION_ENABLED`) searches alternate phrasings alongside the original, and an optional **confidence gate** (`RETRIEVAL_MIN_CONFIDENCE`) nudges the model to abstain on weak matches (ADR 0018). Feeds the `search_documents` tool.
- **Retrieval eval** (`src/evals/retrieval_metrics.py`, `just eval-retrieval <dataset>`) — recall@k / precision@k / hit@k / MRR / nDCG over a labelled query→relevant-chunk set, run through the real pipeline; the way to measure whether a retrieval change actually helps (ADR 0018). Also available from `/admin` ("Retrieval eval"): import a labelled dataset, then trigger runs with **per-run retrieval config overrides** (graph channel / query expansion / HyDE / limits) so you can A/B a knob from the dashboard — each run records the config it used. Runs on the Hatchet worker embedded in the app (needs `HATCHET_CLIENT_TOKEN`; ADR 0020).
- **Tools** (`src/tools/`) — LangChain `@tool`s the model may request. `tools/documents/` holds `search_documents` — the core RAG capability, hybrid retrieval + citation formatting — bound **unconditionally** on every chat call. `tools/data/` holds a curated, read-only `query_data` tool over an admin-registered view registry (parameterized SQL only, never free-form). `tools/math/` holds `calculate` — exact arithmetic through a restricted-AST evaluator, never `eval()`. `tools/calendar/` holds `current_datetime`/`date_difference`/`shift_date` — the calendar grounding a model has no clock for. All three are routed through the 2-layer router. The model only requests calls — execution happens in `RagFlow`'s tool loop, capped at `MAX_TOOL_ROUNDS`, with tool errors returned to the model as structured strings, never raised.
- **Tool routing (2-layer)** (`src/modules/router.py` + `src/tools/router.py` + `storages.postgres.AiTool`/`AiToolDomain` + their `*Exemplar` tables) — the tool-selection path for routed domains (`data`, `calendar`, `math`; `search_documents` bypasses routing entirely). Per query: **Layer 1** (`RouterModule`, LIGHT tier) confirms one of the enabled domains with a self-rated confidence — read with a plain `SELECT`, since a handful of domains is too few for retrieval to narrow (ADR 0002's 2026-07-19 update); **Layer 2** (once confirmed) ranks the confirmed domain's tools by MAX similarity across each tool's exemplars and binds the most-relevant ones *directly* to the master LLM. The tool catalog and its exemplar index are rebuilt from the in-code tools/taxonomy with `just sync-tools`. No domain confidently found binds only `search_documents` plus a "category not supported" notice; a domain found but Layer 2 empty binds only `search_documents`, no notice. Unlike an earlier version of this project, there is **no** forced fallback tool call in code — a query with no relevant match just gets an honest answer from the model.
- **Flows** (`agents/flows/`) — compose modules and the tool loop into multi-step orchestration, keeping graph nodes thin. `RagFlow.chat_reply` carries OTel `@observe` spans (`observability.otel`) — a no-op unless `OTEL_TRACING_ENABLED` is set (see `.env.example`).
- **Graph** (`agents/graph.py`) — a thin wrapper: `START → chat → END`. With the Postgres-backed checkpointer `api.app` wires up (`chat_graph`), thread state persists across calls and across process restarts.
- **Context** (`agents/context.py`) — runtime-injectable config: model chains, temperatures, and **prompts as config** (tagged `langgraph_type: "prompt"` so they're editable in LangGraph Studio without redeploying).
- **Guardrails** (`src/ai_gateway/guardrails/`) — `Guardrail` ABC + `GuardrailVerdict` + `GUARDRAIL_REGISTRY`; `RagFlow.chat_reply` runs the configured pipeline on the latest user message before any tokens are spent, granted per task via `RagSettings.task_guardrails` (env `TASK_GUARDRAILS`). `PIIRedactor` rewrites emails/phones/SSNs/Luhn-valid card numbers to typed numbered placeholders (`<EMAIL_1>`); `PromptInjectionFilter` blocks high-confidence instruction-override/system-prompt-exfiltration phrasings and returns a refusal without calling the model.
- **Storages** (`src/storages/`) — the persistence dependency-injection seam: `Protocol` interfaces (`UserStore`, `ChatThreadStore`, `ObjectStore`, `DocumentStore`, `ChunkStore`, `FigureStore`, `IngestionJobStore` in `interface.py`) that callers depend on, a Postgres/`SQLModel` implementation under `postgres/` (Alembic-migrated, pgvector) plus a RustFS (S3-compatible) implementation under `rustfs/` for uploaded files, and `providers.py` as the one place a `Protocol` is wired to a concrete backend via FastAPI `Depends`.
- **Auth** (`src/auth/`) — argon2 password hashing, short-lived JWT access tokens plus a rotating refresh token (HttpOnly cookie, tracked by `jti` in the `RefreshToken` table so it can be revoked/rotated), depends only on `storages`'s `Protocol` types (never a session or the `storages.postgres.*` classes directly). `get_current_user` is required on every `/chat/*`/`/documents`/`/files/*` route; `ChatThreadOwner` scopes chat threads to the user that started them.
- **Evals** (`src/evals/`) — golden-set runner: cases run through the live `RagFlow` and score against named criteria, via deterministic code checks (answer correctness, tool usage, citation presence, guardrail blocks) plus an LLM-as-judge module (one criterion per call, reasoning-before-verdict) for reply-quality qualities. `just eval` runs the seed set against real models; per-criterion means feed CI thresholds. `just sync-evals` syncs the seed set into a DB catalog so an admin can trigger a run from `/admin` against a model they pick.
- **Tracing/Observability** (`src/ai_gateway/tracing.py` + `src/observability/otel.py`) — in-app OpenTelemetry. This app's Postgres keeps only what must be complete: `observability.otel.UsageSpanProcessor` writes an `llm_usage` row per model attempt (tokens/cost/latency) plus quality `trace_scores`. Full span waterfalls go to **Jaeger** (sampled, `OTEL_SAMPLE_RATE`), correlated by the Hatchet `workflow_run_id`. No-op unless `OTEL_TRACING_ENABLED` is set. See `docs/adr/0008-observability-in-app-otel-not-langfuse.md` and `docs/adr/0021-app-db-keeps-usage-and-scores-jaeger-owns-spans.md`.
- **ML lifecycle / LLMOps** (`src/experiments/`, `src/feedback/`, `src/finetune/`, `src/observability/drift.py`) — the production ML loop, built on the observability layer above: A/B tests + canary rollouts (variant `RagContext` overrides, sticky assignment, auto-rollback), feedback→training-data harvesting (thumbs + passed evals → a reviewable corpus), (simulated) fine-tuning that registers the result model with the gateway, and recent-vs-baseline drift detection. All admin-driven under `/admin` (experiments/training-data/finetune/drift). Full learning guide: **`docs/mlops/`**; rationale in ADR 0014–0016.

## Setup

Tools (Python, ollama, just) are managed with [mise](https://mise.jdx.dev/) — see `.mise.toml`. All commands below are also collected in the `Justfile` — run `just` to list them.

```bash
just init                              # mise install + uv sync
cp .env.example .env                   # then fill in provider keys (or just OLLAMA_API_KEY for a free tier)
```

### Infrastructure (docker compose)

```bash
just up          # postgres + rustfs (just down to stop)
just db-migrate  # apply Alembic migrations (user accounts, chat threads, documents/chunks/figures, uploaded files)
just seed        # apply seed data (db/seed/*.sql) via goose, e.g. a local demo user
```

- **postgres** (`:5433`) — one server hosting two databases: `rag` (user accounts for auth + the document/chunk/figure knowledge base, pgvector, Alembic-managed — and the `chat_graph` checkpointer's conversation history, whose tables `langgraph-checkpoint-postgres` creates and owns itself on startup; Alembic autogenerate ignores them, so they co-locate here with no drop-migration churn), and `hatchet` (the orchestration engine's own schema, created by the compose entrypoint). Run `just db-migrate` once after `just up` before the first register/login call.
- **rustfs** (`:9000` S3 API, `:9001` console) — self-hosted S3-compatible object store backing `POST /files` (uploaded images and documents). Bucket is created automatically on startup, same "no manual setup" pattern as the checkpointer tables.
- Seed data lives in `db/seed/*.sql` and is applied with [goose](https://github.com/pressly/goose) (`mise`-managed), tracked in its own `goose_seed_revisions` table — separate from Alembic's schema migrations. `just db-makeseed name` scaffolds a new sequential seed file; `just seed-down` rolls back the most recent one.

### Ingest a document

```bash
just ingest ./path/to/report.pdf --title "Q3 Report"
```

Or via the API: `POST /files` (multipart upload) → `{path: "/files/<key>"}` per file, then `POST /documents {"source_uris": ["<path>", ...]}` to create a document (a container of one or more files) and queue ingestion; poll `GET /ingestion-jobs/{id}` for status. Add/remove files on an existing document via `POST`/`DELETE /documents/{id}/files`.

### Tracing (in-app OpenTelemetry, optional)

Tracing is a no-op unless `OTEL_TRACING_ENABLED` is set (see `.env.example`). When enabled, token/cost (`llm_usage`) and quality scores (`cost_usd`, `tool_compliance`, `router_degraded`, eval criteria — `trace_scores`) write to this app's own Postgres at 100%, since billing and drift need them complete; full span waterfalls ship to **Jaeger** (`just up-obs`) at `OTEL_SAMPLE_RATE` (default 10%), correlated by the Hatchet `workflow_run_id` that also resolves in the Hatchet dashboard. The Evaluate tab (`just sync-evals` + run a suite from the dashboard against a picked model) reads scores back. Rationale: `docs/adr/0008-observability-in-app-otel-not-langfuse.md` (in-app OTel) and `docs/adr/0021-app-db-keeps-usage-and-scores-jaeger-owns-spans.md` (usage-in-DB, spans-in-Jaeger).

### Observability stack (Prometheus / Loki / Alloy / Grafana, optional)

`just up-obs` also brings up a self-hosted **Grafana** (http://localhost:8001, anonymous admin) wired to three datasources: **Jaeger** (traces, above), **Loki** (logs), and **Prometheus** (metrics). Logs work out of the box with no env flag — **Alloy** tails the repo-root `logs/app.log` that `just dev` writes, parses the plain-text log format (`src/pkg/logging_utils.py`), promotes `level`/`logger` to Loki labels, and pushes to Loki; the provisioned "Business RAG — Logs" dashboard reads it back. Prometheus only self-scrapes today — the backend exposes no `/metrics` endpoint yet (metrics/traces flow through OTel into Postgres/Jaeger), but the datasource and a commented scrape target are in place for when it does. Config lives in `local/observability/`; `just down-obs` stops the stack (volumes persist).

## Run

```bash
just dev      # the FastAPI app (uvicorn, --reload) on :3000
just worker   # the Hatchet worker (runs chat turns + background jobs), reloading
just web-dev  # the web UI (Vite, hot reload) on :8000, alongside it
```

Endpoints:

- Web UI (`web/`), served as its own process/service — never mounted into the FastAPI app: chat with token streaming, citations, image paste/upload attachments, document upload/ingestion status, circuit-state health badge
- `GET /health` — liveness + circuit breaker state per provider
- `POST /auth/register` — `{"email": "...", "password": "..."}` → created user
- `POST /auth/login` — `{"email": "...", "password": "..."}` → `{"access_token": "...", "token_type": "bearer"}`; also sets an HttpOnly refresh-token cookie (scoped to `/auth`)
- `POST /auth/refresh` — exchanges the refresh-token cookie for a new access token, rotating the cookie in the same call
- `POST /auth/logout` — revokes the refresh token and clears its cookie
- `GET /auth/me` — the authenticated user
- `POST /files` — *(requires auth)* multipart image or document upload → `{"path": "/files/<key>"}`
- `GET /files/{key}` — *(requires auth)* streams a previously uploaded file (404 if not owned by the caller)
- `POST /documents` — *(requires auth)* `{"source_uris": ["/files/<key>", ...], "title?": "..."}` → creates a document (container of one or more files) + queues ingestion, 202
- `GET/POST /documents/{id}/files` — *(auth / admin)* list a document's files (sub-documents) / add more and ingest them
- `DELETE /documents/{id}/files/{file_id}` — *(admin)* remove one file (its chunks/figures + uploaded blob), recompute container status
- `PATCH /documents/{id}/files/{file_id}` — *(admin)* `{title}` set one file's display title
- `GET /documents/{id}/knowledge-graph` — *(requires auth)* that document's extracted entities/relations, `{"nodes": [...], "edges": [...]}`
- `GET /ingestion-jobs/{id}` — *(requires auth)* ingestion job status
- `POST /chat/stream` — *(requires auth)* `{"message": "...", "image_path": "..."}` → SSE token stream, scoped to the caller's own threads

## Test

```bash
just test   # uv run pytest
just eval   # golden-set evals vs live models
just lint   # uv run ruff check .
just fmt    # ruff check --fix + ruff format
```

Tests stub LLM calls — no API keys are needed to run the suite. Auth/DB tests run against an in-memory SQLite engine (`tests/conftest.py`), never a real Postgres; uploaded-file tests use an in-memory `FakeObjectStore` (also in `tests/conftest.py`), never a real RustFS. One `tests/test_*.py` per area — see `CLAUDE.md` for the full layout.

Run a single test: `uv run pytest tests/test_gateway.py::test_name -v`

## Adding a provider

1. `uv sync --extra anthropic` (or `--extra google`)
2. Set the API key in `.env`
3. Add `"<provider>:<model>"` to a chain in `MODEL_CHAINS` (or a per-task chain in `RagContext`)

## Adding a capability

See `CLAUDE.md`'s "Adding a capability" section and the `add-capability` Claude Code skill.

## Adding a tool

See `CLAUDE.md`'s "Adding a tool" section and the `add-tool` Claude Code skill.
