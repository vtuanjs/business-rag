---
paths:
  - "**/*.py"
---

# Style & testing rules

## Style

- Python 3.12+, `ruff` is the single formatter/linter — run `just fmt` before finishing any change; `uv run ruff format --check .` must pass, not just `ruff check`.
- Everything crossing a boundary is a typed Pydantic model (module I/O, API bodies, graph state, settings). No dicts-as-contracts.
- Module docstrings explain *why the layer exists*; keep that idiom for new files. Inline comments only for non-obvious constraints (e.g. why a cap exists), never narration.
- No dead code or speculative seams. If something isn't used, **remove it — don't comment it out** and don't keep it "for later" (no config field, function, or code path with no live caller; no commented-out blocks; no env var nothing reads). Git history is the archive. Add the abstraction back when there's an actual caller, not before. This applies to `.env`/`.env.example`/compose too: delete an unused key rather than leaving it commented (a genuinely-optional example knob a user might enable is the one exception, and it stays commented *with* a one-line why).
- Prompts are config: prompt *text* lives in `data/prompts/<name>.yaml`, read via `prompts.loader.load_prompt(name)`. Each module still exposes a `DEFAULT_*_PROMPT` constant next to it (`DEFAULT_*_PROMPT = load_prompt("<name>").prompt`) so call sites are unchanged; `chat`/`memory` are additionally surfaced through `RagContext` with `langgraph_type: "prompt"` metadata for runtime override. Never inline new prompt text as a Python string literal — add a `data/prompts/*.yaml` file instead, and run `just sync-prompts` after adding/editing one.
- Enums over raw strings for anything with a fixed vocabulary (`TaskType`, `ModelTier`, `Provider`, `Model`, `evals.runner.Criterion`). If a raw string/number is repeated across call sites or named in a dict key (e.g. `CODE_CRITERIA`/`JUDGE_RUBRICS`/`CRITERION_THRESHOLDS`), it's a fixed vocabulary — give it an enum (`StrEnum` when the plain-string value still needs to flow in from elsewhere, e.g. `EvalCase.criteria`) rather than hardcoding the literal at each use. A repeated non-enumerable literal (a threshold, a limit, a magic number) still gets a named module-level constant instead of being inlined more than once.

## Testing

- The suite MUST run with no API keys and no network. Never write a test that hits a real provider.
- Stubbing patterns already in the repo — reuse them, don't invent new ones:
  - Gateway-level: `FakeClient` + `make_gateway(...)` in `tests/test_gateway.py` (scripted failures, overridden `_client`).
  - Flow-level: `ScriptedGateway` (scripted replies, records call kwargs) — see `tests/test_tool_router.py`/`tests/test_evals.py`.
  - Auth/DB/upload: in-memory SQLite engine + `FakeObjectStore` in `tests/conftest.py` — never a real Postgres/RustFS.
  - Gateway stub hooks (cache/tracer): `tests/test_gateway_hooks.py`.
- Settings in tests: construct `Settings(_env_file=None, ...)` so a developer's real `.env` never leaks into a test.
- Every new behavior ships with tests in the same change: happy path, the failure path (fallback/error string/budget), and config-driven variation where relevant.
- Async tests are plain `async def` (asyncio auto mode is configured) — no `@pytest.mark.asyncio` needed.

## Definition of done for any change

1. `uv run pytest -q` — all green
2. `uv run ruff check .` — clean
3. `uv run ruff format --check .` — clean
4. Docs updated if a layer/command/endpoint changed: `CLAUDE.md`, `README.md`
