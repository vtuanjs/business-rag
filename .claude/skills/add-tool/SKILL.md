---
name: add-tool
description: Add a new model-invokable tool (function calling) to the RAG backend. Use when asked to add a tool, lookup, or any capability the LLM should be able to call during chat.
---

# Add a tool

Tools are the model's permission boundary: the model *requests*, the flow's bounded loop *executes*, `TOOL_REGISTRY` is the whitelist. Reference implementation: `src/tools/business_data/tools.py`.

Tools live in per-domain packages (`src/tools/<domain>/`), each with `tools.py` (raw `@tool`s + the domain's `RAW_TOOLS` list) and `__init__.py` (re-exports `RAW_TOOLS`). There's no per-task domain allowlist — `tools.router.ToolRouter` always searches every domain and binds the relevant one's raw tools directly to the model — no sub-agent, one small set of schemas per call — see the "Tool routing"/"Tool domains" bullets in `CLAUDE.md`. (`tools/documents/` is a deliberate exception to this shape — no raw tools in the routed-catalog sense, and `search_documents` *is* a real bindable tool, bound unconditionally on every call — the core RAG capability, not something routing should gate. See the "Tools" bullet in `CLAUDE.md` if you're touching that specifically.)

## Authoring rules (non-negotiable)

- **The docstring is the selection prompt.** State exactly *when* to use the tool, what it supports, and give one worked example. Vague descriptions cause wrong tool selection.
- **Typed, constrained parameters.** Plain typed args on the `@tool` function; prefer enums/floats over free strings where possible.
- **Never raise.** Validate args and return structured error *strings* (`"Error: ..."`) the model can react to. A raised exception is a bug (the loop catches it, but as a last resort).
- **Never execute model-supplied code or SQL built from arguments.** `tools/business_data/registry.py`'s `ViewSpec` is the pattern for structured-data access: a fixed, hand-authored `SELECT` plus an allowlist of filter columns, never string-concatenated with caller input.
- **Bounded compute.** Guard anything a hostile argument could blow up.
- Few, well-scoped tools beat many overlapping ones — extend an existing tool before adding a near-duplicate.

## Steps

1. Write the `@tool` function in the right domain's `tools.py` (`src/tools/<domain>/tools.py`). For a genuinely new domain, create `<domain>/tools.py` + `__init__.py` following an existing domain (e.g. `business_data/`).
2. Add it to the domain's `RAW_TOOLS` list in `tools.py` — `__init__.py` re-exports that one list. `TOOL_REGISTRY` picks it up automatically from `RAW_TOOLS` — no registry edit needed for a tool in an existing domain. No per-task grant step either — there's no domain allowlist, every task's routing reaches every domain automatically (see the "Tool routing" bullet in `CLAUDE.md`). A new domain still needs a `ToolDomain` member (`src/tool_names.py`) + a `_CATALOG_DOMAINS` entry and a one-line domain description in a new `data/tool_exemplars/<domain>.yaml` file (`tools/__init__.py` reads these via `tools.exemplars`).
3. Run `just sync-tools` to embed the new/changed tool into the `ai_tools` catalog, and a new domain's description into `ai_tool_domains` (needs Postgres + the embedding model). Until a tool is synced, Layer 2 can't retrieve it for an otherwise-routable domain — the flow falls back to binding just `search_documents` for that query. Until a new domain is synced into `ai_tool_domains`, Layer 1a can never route to it at all. CI's mocked suite doesn't need this (it stubs `embed_text` to a no-op, which degrades routing deterministically — see `tests/conftest.py`'s autouse fixture).
4. If a chain's models can't tool-call, that's already handled (`MODEL_CAPABILITIES` + graceful degradation) — don't special-case it.
5. Tests in `tests/test_<domain>_tools.py`: happy paths (parametrized), every error branch as a returned `"Error: ..."` string, and hostile input rejected. Add/extend the registry coverage in `tests/test_tool_domains.py` if you added a tool to `RAW_TOOLS`.
6. If the new tool could plausibly be confused with an existing one in the same domain (overlapping wording, similar parameters), stress-test tool *selection* against the live model chain: `just check-tool-domain <domain> "<question>" expect="<substring>"` (`src/evals/tool_domain_check.py`). This is the one thing the mocked test suite can't catch — it scripts the "right" model behavior, so a live model picking the wrong tool never shows up there.
7. Update the Tools/Tool routing/Tool domains bullets in `CLAUDE.md`/`README.md` if the tool set meaningfully changed.

## Gate

`uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
