# Study Buddy

Multi-agent AI tutor backend built on **LangGraph**, with a **multi-provider AI gateway** (circuit breaker + fallback chains). OpenAI is the primary provider; Anthropic and Google are optional fallbacks; Ollama is a free no-key fallback for local dev.

> **Design decisions** — the "why" behind non-obvious choices (provider ordering, tool routing, escalation, package boundaries, image storage, caching, auth) lives in [`docs/adr/`](docs/adr/README.md). For working in the codebase with Claude Code, see [`CLAUDE.md`](CLAUDE.md).

## Architecture

```
FastAPI (src/api/app.py)  ← REST + SSE streaming
        │
LangGraph graph (src/agents/graph.py)  ← command router
        │
Flows (agents/flows/)  ← multi-step LLM orchestration + bounded tool loop
        │                ├── Modules (src/modules/)  ← typed single-LLM-call units
        │                └── Tools (src/tools/)      ← model-invokable capabilities
        │
AI Gateway (src/ai_gateway/)  ← multi-provider, circuit breaker, retry, fallback, model tiers
        │
LLM providers (OpenAI → Anthropic → Google → Ollama, in fallback order)
```

`src/ai_gateway`, `src/auth`, `src/storages`, and `src/middlewares` are separate top-level packages from the tutor-domain packages (`src/agents`, `src/evals`, `src/examples`, `src/modules`, `src/tools`) — none of them depend on tutor-specific code, so each could be extracted/reused independently.

Layer rules:

- **Gateway** (`src/ai_gateway/`) — the only place that talks to provider SDKs (via LangChain `init_chat_model`). Model IDs are `"<provider>:<model>"` strings (e.g. `"openai:gpt-4o-mini"`, `"ollama:qwen3:4b"`). Every call gets: per-provider **circuit breaker** (CLOSED → OPEN → HALF_OPEN), bounded **retry with exponential backoff** for transient errors, and a **fallback chain** across providers. Providers without an API key in `.env` are skipped automatically — with only `OLLAMA_API_KEY` set, every chain falls through to an Ollama Cloud `gpt-oss:*-cloud` model (Ollama Cloud's free tier), so the whole stack is runnable for free before adding any provider keys.
- **Model tiers & task weights** — each task (`TaskType`: `chat` | `hint` | `solution`) maps to a weight tier (`ModelTier`: `light` | `standard` | `heavy`) via `TutorSettings.task_weights`; every fallback chain in the gateway — the three tiers plus the `escalation`/`router`/`default` chains — lives in one place, `Settings.model_chains`, keyed by `ModelChainName`. `ai_gateway.weight_resolver.escalate_for_input_size` bumps a task one tier when its input exceeds `WEIGHT_ESCALATION_TOKEN_THRESHOLD`. All env-configurable (`MODEL_CHAINS`) — routing changes are config, not code.
- **Modules** (`src/modules/`) — smallest reusable LLM-call unit: a `BaseModule` subclass with typed Pydantic input/output and a `ModuleConfig` (model chain, temperature, system prompt). Modules never call a provider SDK directly, only `AIGateway.chat(...)` — no ad hoc `llm.invoke` anywhere else in the codebase.
- **Tools** (`src/tools/`) — LangChain `@tool`s the model may request, one package per domain: `math` (`calculate` safe AST arithmetic, `solve_equation`, primality/factorization/gcd-lcm/factorial/fibonacci), `text` (string manipulation + base64/URL encoding), `measurement` (unit conversion + geometry), `quant` (descriptive statistics + finance), `datetime` (calendar arithmetic + current time), `physics` (kinematics/energy/circuits) — ~50 raw tools total. Each domain package has `tools.py` (the raw tools) and `__init__.py` (re-exports `RAW_TOOLS`); tools are selected/bound directly by the 2-layer router (see below), no per-domain sub-agent, no per-task domain allowlist — every task's routing reaches every synced domain. All raw tools plus `escalation_tools_agent` are registered by name in `TOOL_REGISTRY` (the whitelist). The model only requests calls — execution happens in `TutorFlow`'s tool loop, capped at `MAX_TOOL_ROUNDS`, with tool errors returned to the model as structured strings, never raised. When tools are passed, the gateway narrows the model chain to tool-capable models (`MODEL_CAPABILITIES`); if none is available the flow degrades to plain chat.
- **Tool routing (2-layer)** (`src/modules/router.py` + `src/tools/router.py` + `storages.postgres.AiTool`/`AiToolDomain` + their `*Exemplar` tables) — the only tool-selection path, always on (no disable switch, no domain allowlist). Per query: **Layer 1a** ranks every domain by MAX similarity across its example queries (`ai_tool_domain_exemplars`), narrowing to a few candidates; **Layer 1b** (`RouterModule`, LIGHT tier) confirms one candidate with a self-rated confidence; **Layer 2** (once confirmed) ranks the confirmed domain's tools by MAX similarity across each tool's exemplars (`ai_tool_exemplars`) and binds the most-relevant ones *directly* to the master LLM — no sub-agent hop. Retrieval is exemplar-based (concrete example queries), not description-based: query↔example-query similarity is far stronger than query↔abstract-description, so short/numeric queries (`"2313 x 3333 = ?"`) route reliably where description embeddings were noise. Both catalogs and their exemplar indexes are rebuilt from the in-code tools/taxonomy with `just sync-tools`. No domain confidently found (empty/unsynced domain catalog, DB/embedding error, or every candidate rejected) binds only `escalation_tools_agent` plus a "category not supported" notice injected into the model's context; a domain found but Layer 2 empty binds only `escalation_tools_agent`, no notice. `TutorSettings.task_tools` is a narrow escape hatch, not an ACL — non-empty raw tool names there bypass routing entirely; empty (the default) always routes.
- **Tool domains** (`src/tool_names.py` + `src/tools/domain_agent.py`) — `DomainToolName` has one member left, `ESCALATION`; every other domain's former "domain tool name" was a routing-taxonomy label with no grant purpose once the router dropped its domain allowlist, so those members were removed. `ToolDomain` (`MATH`, `TEXT`, ...) remains the real domain taxonomy Layer 1a/1b classify into. `escalation_tools_agent` is the one real bindable tool (`tools.domain_agent.make_domain_tool`), bound **unconditionally** on every call. Add a new domain by adding a package here and listing its `ToolDomain` in `_CATALOG_DOMAINS` — it becomes reachable automatically once synced, no per-task grant needed.
- **Flows** (`agents/*/flows/`) — compose modules and the tool loop into multi-step orchestration, keeping graph nodes thin. `TutorFlow.chat_reply`/`_execute_tool` carry OTel `@observe` spans (`observability.otel`) — a no-op unless `OTEL_TRACING_ENABLED` is set (see `.env.example`).
- **Graph** (`agents/graph.py`) — a command router: the client sets `routing_command` (`chat` | `hint` | `solution`) and each invocation runs one capability node. With the Postgres-backed checkpointer `api.app` wires up (`chat_graph`), thread state persists across calls and across process restarts.
- **Context** (`agents/context.py`) — runtime-injectable config: model chains, temperatures, and **prompts as config** (tagged `langgraph_type: "prompt"` so they're editable in LangGraph Studio without redeploying).
- **Guardrails** (`src/ai_gateway/guardrails/`) — `Guardrail` ABC + `GuardrailVerdict` + `GUARDRAIL_REGISTRY`; `TutorFlow.chat_reply` runs the configured pipeline on the latest user message before any tokens are spent, granted per task via `TutorSettings.task_guardrails` (env `TASK_GUARDRAILS`). `PIIRedactor` rewrites emails/phones/SSNs/Luhn-valid card numbers to typed numbered placeholders (`<EMAIL_1>`), tuned for precision so pasted math data survives; `PromptInjectionFilter` blocks high-confidence instruction-override/system-prompt-exfiltration phrasings and returns a refusal without calling the model.
- **Storages** (`src/storages/`) — the persistence dependency-injection seam: `Protocol` interfaces (`UserStore`, `ChatThreadStore`, `ObjectStore` in `interface.py`) that callers depend on, a Postgres/`SQLModel` implementation under `postgres/` (Alembic-migrated) plus a RustFS (S3-compatible) implementation under `rustfs/` for uploaded images, and `providers.py` as the one place a `Protocol` is wired to a concrete backend via FastAPI `Depends`.
- **Auth** (`src/auth/`) — argon2 password hashing, short-lived JWT access tokens plus a rotating refresh token (HttpOnly cookie, tracked by `jti` in the `RefreshToken` table so it can be revoked/rotated), depends only on `storages`'s `Protocol` types (never a session or the `storages.postgres.*` classes directly). `get_current_user` is required on every `/tutor/*` route; `ChatThreadOwner` scopes chat threads to the user that started them.

- **Evals** (`src/evals/`) — golden-set runner: cases run through the live flows and score against named criteria, via deterministic code checks (answer correctness, hint leakage, tool usage, guardrail blocks) plus an LLM-as-judge module (one criterion per call, reasoning-before-verdict) for pedagogy qualities. `just eval` runs the seed set against real models; per-criterion means feed future CI thresholds. `just sync-evals` syncs the seed set into a DB catalog so an admin can trigger a run from `/admin` against a model they pick.
- **Tracing/Observability** (`src/ai_gateway/tracing.py` + `src/observability/otel.py`) — in-app OpenTelemetry tracing: `GatewayTracer.OtelTracer` emits a span per model attempt/cache hit, `observability.otel.PostgresSpanProcessor` exports every span into Postgres (`trace_sessions`/`trace_spans`/`trace_scores`) with no external service required. No-op unless `OTEL_TRACING_ENABLED` is set. Browsable in `/admin` (Sessions/Evaluate tabs). See `docs/adr/0008-observability-in-app-otel-not-langfuse.md` for why this replaced Langfuse.

### Stub layers (wired in, bodies are safe no-ops/passthroughs)

These layers are already integrated into the call paths, but their bodies are placeholders that never raise — they return the original input or a neutral value, so today they change nothing at runtime. Each stub body carries a `TODO(<layer>)` marker; the file docstring states the implementation plan.

- **Caching** (`src/ai_gateway/cache.py`) — `KVCache` protocol; `AIGateway.chat` consults the cache before the fallback loop and populates it on success (plain text calls only — never schema/tool calls). The cache defaults to `None` (no caching); `SemanticCache` is the placeholder backend.
- **Memory** (`src/agents/memory.py`) — `condense_history`; `chat_reply` calls it before prompt building and injects the rolling summary as a system message. Currently returns history unchanged.

## Setup

Tools (Python, ollama, just) are managed with [mise](https://mise.jdx.dev/) — see `.mise.toml`. All commands below are also collected in the `Justfile` — run `just` to list them.

```bash
just init                              # mise install + uv sync
cp .env.example .env                   # then fill in OPENAI_API_KEY (others optional)
```

### Ollama (local LLM)

Installed and run natively via mise instead of Docker, so it isn't capped by the Docker VM's resource limits.

```bash
just ollama-up           # start the local model server + pull the default model
just ollama-down         # stop the local model server
```

- **ollama** (`:11434`) — optional local model server, registered as the `ollama` provider. No default chain uses it (the free last-resort fallback is Ollama Cloud's `gpt-oss:*-cloud`, needing `OLLAMA_API_KEY`); point `OLLAMA_API_URL` back here to run fully offline. Embeddings no longer use Ollama — they run in-process via sentence-transformers (`uv sync --extra huggingface`).

### Infrastructure (docker compose)

```bash
just up          # postgres + rustfs (just down to stop)
just db-migrate  # apply Alembic migrations (user accounts, chat thread ownership, uploaded files)
just seed        # apply seed data (db/seed/*.sql) via goose, e.g. a local demo user
```

- **postgres** (`:5433`) — backs the custom FastAPI app's `chat_graph` checkpointer (conversation history, via `langgraph-checkpoint-postgres`, tables created automatically on startup) plus user accounts for auth. Run `just db-migrate` once after `just up` before the first register/login call.
- **rustfs** (`:9000` S3 API, `:9001` console) — self-hosted S3-compatible object store backing `POST /tutor/files` (uploaded images for chat/hints/solution). Bucket is created automatically on startup, same "no manual setup" pattern as the checkpointer tables.
- Seed data lives in `db/seed/*.sql` and is applied with [goose](https://github.com/pressly/goose) (`mise`-managed), tracked in its own `goose_seed_revisions` table — separate from Alembic's schema migrations. `just db-makeseed name` scaffolds a new sequential seed file; `just seed-down` rolls back the most recent one.

### Tracing (in-app OpenTelemetry, optional)

Tracing is a no-op unless `OTEL_TRACING_ENABLED` is set (see `.env.example`). When enabled, spans (gateway calls, model attempts, flow methods, tool calls, cache hits) and scores (`cost_usd`, `tool_compliance`, `router_degraded`, eval criteria) export straight into this app's own Postgres — `trace_sessions`/`trace_spans`/`trace_scores` — no external tracing service to run or pay for. Browsable in `/admin`'s Sessions tab (the session + its full span/score waterfall) and the Evaluate tab (`just sync-evals` + run a suite from the dashboard against a picked model). Full rationale for moving off Langfuse to this: `docs/adr/0008-observability-in-app-otel-not-langfuse.md`.

## Run

```bash
just dev      # the FastAPI app (uvicorn, --reload) on :3000
just web-dev  # the web UI (Vite, hot reload) on :8000, alongside it
```

Endpoints:

- Web UI (`web/`), served as its own process/service — never mounted into the FastAPI app: chat with token streaming, image paste/upload attachments, hints, worked solutions, circuit-state health badge
- `GET /health` — liveness + circuit breaker state per provider
- `POST /auth/register` — `{"email": "...", "password": "..."}` → created user
- `POST /auth/login` — `{"email": "...", "password": "..."}` → `{"access_token": "...", "token_type": "bearer"}`; also sets an HttpOnly refresh-token cookie (scoped to `/auth`)
- `POST /auth/refresh` — exchanges the refresh-token cookie for a new access token, rotating the cookie in the same call
- `POST /auth/logout` — revokes the refresh token and clears its cookie
- `GET /auth/me` — the authenticated user
- `POST /tutor/files` — *(requires auth)* multipart image upload → `{"path": "/tutor/files/<key>"}`, to attach via `image_path` below
- `GET /tutor/files/{key}` — *(requires auth)* streams a previously uploaded image (404 if not owned by the caller)
- `POST /tutor/hints` — *(requires `Authorization: Bearer <token>`)* `{"question": "...", "student_attempt": "...", "image_path": "..."}` → progressive hints (no answer)
- `POST /tutor/solution` — *(requires auth)* `{"question": "...", "image_path": "..."}` → overview, steps, final answer
- `POST /tutor/chat/stream` — *(requires auth)* `{"message": "...", "image_path": "..."}` → SSE token stream, scoped to the caller's own threads

## Test

```bash
just test   # uv run pytest
just eval   # golden-set evals (runner is a stub for now)
just lint   # uv run ruff check .
just fmt    # ruff check --fix + ruff format
```

Tests stub LLM calls — no API keys are needed to run the suite. Auth/DB tests run against an in-memory SQLite engine (`tests/conftest.py`), never a real Postgres; uploaded-image tests use an in-memory `FakeObjectStore` (also in `tests/conftest.py`), never a real RustFS. Tests cover the circuit breaker state machine (`test_circuit_breaker.py`), gateway fallback/retry/skip logic including vision-model routing (`test_gateway.py`), the gateway's stub hooks (`test_gateway_hooks.py`), graph routing (`test_graph.py`), guardrails (`test_guardrails.py`), module content rendering (`test_modules.py`), auth (`test_auth.py`), the API layer including chat-thread ownership and uploaded-file endpoints (`test_app.py`), the sample tools (`test_tools.py`), and the flow's tool loop including image-attachment hydration (`test_tool_loop.py`).

Run a single test: `uv run pytest tests/test_gateway.py::test_name -v`

## Adding a provider

1. `uv sync --extra anthropic` (or `--extra google`)
2. Set the API key in `.env`
3. Add `"<provider>:<model>"` to a chain in `MODEL_CHAINS` (or a per-capability chain in `TutorContext`)

## Adding a capability

1. New `Module` in `src/modules/` (typed input/output + default prompt)
2. Call it from `TutorFlow` (or a new flow)
3. Add a node + `RoutingCommand` in `graph.py`/`state.py`, expose in `api/app.py`
4. Register the task in `TaskType` and give it a weight in `TutorSettings.task_weights` (and tools in `task_tools` if it needs any)

## Adding a tool

1. Define it with `@tool` in the right domain's `tools.py` (`src/tools/<domain>/tools.py`; new domain → new package with `tools.py` + `agent.py` + `__init__.py`) — the docstring is the selection prompt: say exactly when to use it; validate args, return error *strings* (never raise)
2. Add it to that domain's `agent.py` tool list (so its `<domain>_tools_agent` sub-agent can call it) and to `RAW_TOOLS`/`__all__` in the domain's `__init__.py`
3. It's picked up automatically in `TOOL_REGISTRY` (`src/tools/__init__.py`) via the domain's `RAW_TOOLS` — no registry edit needed for tools in an existing domain
4. Tasks are granted the domain's *domain* tool, not raw tools directly — see `TutorSettings.task_tools` (or env `TASK_TOOLS='{"chat": ["math_tools_agent"]}'`)
