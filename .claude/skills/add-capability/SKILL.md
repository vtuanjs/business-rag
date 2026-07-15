---
name: add-capability
description: Scaffold a new tutor capability end-to-end (module → flow → graph node → API → settings → tests). Use when asked to add a new feature/capability/command to the tutor, e.g. "add a quiz generator" or "add concept explanations".
---

# Add a tutor capability

Work through the layers bottom-up. Use `hint` as the reference implementation at every step (`src/modules/hint.py`, then follow its call path upward).

## Steps

1. **Task identity** — add a member to `TaskType` (`src/task_type.py`) and to `RoutingCommand` (`src/agents/state.py`). Same string value for both.

2. **Module** (`src/modules/<name>.py`) — copy the `hint.py` shape:
   - `DEFAULT_<NAME>_PROMPT` constant (the system prompt, written as a contract: role, hard rules, output expectations)
   - `<Name>Input` / `<Name>Output` Pydantic models (constrain outputs: `min_length`, enums, etc.)
   - `<Name>Module(BaseModule[Input, Output])` with `output_schema` and `render_input`
   - `default_<name>_config() -> ModuleConfig`

3. **Flow** — add a `generate_<name>` method to `TutorFlow` (or a new flow class if it's multi-step), building the module from `TutorContext` fields.

4. **Context** (`agents/context.py`) — add `<name>_model_chain`, `<name>_temperature`, and `<name>_system_prompt` (use `_prompt_field` so it's editable in LangGraph Studio). Optional per-task knobs follow the same pattern: `<name>_max_tokens`, and `<name>_thinking`/`<name>_thinking_budget_tokens` if the task benefits from extended reasoning (see `solution_*` — a safe no-op on models without a thinking mode).

5. **State** (`state.py`) — add the output field; extend `validate_command_requirements` if the command has required inputs.

6. **Graph** (`graph.py`) — add the node (3 lines: flow, call, state delta), register it in `add_conditional_edges` and `add_edge(..., END)`, and extend `default_context(state)` with `settings.model_chain_for(TaskType.<NAME>, input_chars=...)`.

7. **Settings** (`src/settings.py`) — give the task a weight in `task_weights` (light = cheap/simple, standard = default, heavy = needs the strongest models). Grant tools in `task_tools` only if the capability should call them. If the capability takes free-form user input, consider granting input guardrails in `task_guardrails` (registry: `ai_gateway/guardrails/__init__.py`).

8. **API** (`src/api/app.py`) — request model + endpoint following `POST /tutor/hints`; map `AllProvidersFailedError` → 503 via `_invoke`. If the capability should accept an uploaded image, follow the hints/solution pattern: optional `image_path` on the request, hydrated via `_hydrate_image_url` into a `data:` URI state field, with the module's `render_input` returning a multimodal content list.

9. **Tests** — extend `tests/test_graph.py` (routing + validation, stub the flow) and add module/flow tests with `ScriptedGateway` if there's logic beyond a single call. Consider adding an `EvalCase` for the new capability in `evals/__main__.py` — CI's eval job gates on `CRITERION_THRESHOLDS`.

10. **Docs** — update the Endpoints section in `CLAUDE.md` and `README.md`.

## Gate

Finish with `uv run pytest -q && uv run ruff check . && uv run ruff format --check .` — all clean.
