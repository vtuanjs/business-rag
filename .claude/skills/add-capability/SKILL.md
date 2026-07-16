---
name: add-capability
description: Scaffold a new LLM-backed capability end-to-end (module → task type → settings → call site → tests). Use when asked to add a new feature/task to the RAG backend, e.g. "add a document summarizer" or "add a query-rewriting step".
---

# Add a capability

Work through the layers bottom-up. Use `modules/summary.py` as the reference implementation for a single typed LLM call, or `agents/flows/rag_flow.py`'s `chat_reply` for a multi-step orchestration.

## Steps

1. **Task identity** — add a member to `TaskType` (`src/task_type.py`).

2. **Module** (`src/modules/<name>.py`) — copy `modules/summary.py`'s shape:
   - `DEFAULT_<NAME>_PROMPT = load_prompt("<name>").prompt`, backed by a new `data/prompts/<name>.yaml` (prompts are config — never a Python string literal)
   - `<Name>Input` / `<Name>Output` Pydantic models (constrain outputs: `min_length`, enums, etc.)
   - `<Name>Module(BaseModule[Input, Output])` with `output_schema` and `render_input`
   - `default_<name>_config() -> ModuleConfig`

3. **Call site** — decide whether this is:
   - part of the existing chat turn (call the module from `RagFlow.chat_reply`, e.g. how `condense_history` calls `SummaryModule`), or
   - a new standalone flow + endpoint (add a flow class under `agents/flows/`, a route in `api/app.py`, following the `/chat/stream` pattern for request shape/error mapping — `AllProvidersFailedError`/`GatewayError` → 503), or
   - an ingestion-time step (follow `ingestion/enrich.py`'s shape — a module called once per chunk/document from `ingestion/sync.py`).

4. **Context/config** — if it's a chat-turn addition, thread its model chain/temperature/prompt through `agents/context.py::RagContext` (use `_prompt_field` so it's editable in LangGraph Studio). If it's ingestion-time, it just needs a `TaskType` weight — no context field.

5. **Settings** (`src/settings.py`) — give the task a weight in `task_weights` (light = cheap/simple, standard = default, heavy = needs the strongest models). If the capability takes free-form user input, consider granting input guardrails via `task_guardrails` (registry: `ai_gateway/guardrails/__init__.py`).

6. **Tests** — module tests with a stubbed gateway (`ScriptedGateway`-style, see `tests/test_tool_router.py`/`tests/test_evals.py`) if there's logic beyond a single call. Consider adding an `EvalCase` (`data/evals/<id>.yaml`) for the new capability — `just eval`/CI gates on `CRITERION_THRESHOLDS`.

7. **Docs** — update the Endpoints section in `CLAUDE.md` and `README.md` if a new route was added.

## Gate

Finish with `uv run pytest -q && uv run ruff check . && uv run ruff format --check .` — all clean.
