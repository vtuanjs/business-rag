# 0004 — Standalone packages & enforced import direction

## Context

The codebase mixes tutor-specific logic with generic AI/persistence/HTTP/auth machinery. Without a rule, these tangle and none can be reused or tested in isolation.

## Decision

`ai_gateway`, `auth`, `storages`, `middlewares`, `observability` are separate top-level wheel-target packages (`pyproject.toml`) that **never** depend on the tutor-domain packages (`agents`, `evals`, `examples`, `modules`, `tools`, plus the standalone `settings.py`/`status.py`/`task_type.py`/`tool_names.py`). Each is independently extractable.

`api` is also its own top-level package, but is the deliberate exception: it's the FastAPI gateway sitting at the top of the import chain below, and its job *is* to call into the tutor-domain packages (`agents`'s graph, `modules`) as a handler. `api.platform` (the former `platform_api`, merged in 2026-07) is the one file inside it held to the same no-tutor-domain-import rule as the packages above, since it's tutor-agnostic on purpose (see `.claude/rules/architecture.md`).

Enforced import direction (see `.claude/rules/architecture.md` — path-scoped `*.py` rules, not advice):

```
api → graph → flows → { modules, tools } → ai_gateway → provider SDKs
```

- Provider SDKs (`init_chat_model`, `llm.invoke`, provider clients) appear **only** inside `ai_gateway`. Everything else routes through `AIGateway.chat(...)`.
- `storages`/`auth`/`observability`/`middlewares` never import a tutor-domain package (nor does `api.platform`, the one file inside `api` held to that rule).
- `pkg/` is dependency-free helpers (no third-party, no other src package) — any layer may import it.
- Model *names* never appear above `ai_gateway` — feature code knows only the *task*, resolved to a tier/chain in settings.

**2026-07-10:** the former `src/ai_tutor/` package was flattened directly into `src/` (`agents`, `evals`, `examples`, `modules`, `tools`, plus `settings.py`/`status.py`/`task_type.py`/`tool_names.py` as bare top-level modules) — it wrapped almost the entire app's business logic, and the project itself is named `ai-tutor`, so the extra namespace was redundant stutter rather than a meaningful boundary. The rules above are unchanged in substance: everywhere they used to say "don't import `ai_tutor`," read it as "don't import any tutor-domain package."

## Deliberate exceptions

`ai_gateway` may import three `storages.providers` functions — `get_chat_cache_store`, `get_circuit_breaker_store`, and (Protocol only) the embedding-cache seam — reusing the project's existing Redis/Postgres infra instead of standing up a second persistence layer. No other `ai_gateway`→`storages` import is allowed.

## Consequences

- Swapping a backend or faking one in tests touches only `storages/providers.py` — the single Protocol→backend wiring seam. Call sites depend on `Protocol` types, never concrete `storages.<backend>.*`.
- Every external system (DB, SDK, cache, tracer) is reached through an injected Protocol, never constructed inline at the call site.
