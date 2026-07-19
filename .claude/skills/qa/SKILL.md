---
name: qa
description: Run this project's full quality gate (tests, lint, format) and fix what fails. Use before declaring any change done, before commits, or when asked to "check", "verify", or "run QA".
---

# QA gate

Run all three, in order. A change is not done until all pass.

```bash
uv run pytest -q                  # 1. full suite — stubs only, needs no API keys / network
uv run ruff check .               # 2. lint
uv run ruff format --check .      # 3. formatting (run `just fmt` to fix, then re-run)
```

## On failure

- **Test failure**: read the assertion, fix the code (or the test if the behavior change was intended and the test encodes the old behavior). Re-run just that test first: `uv run pytest tests/<file>.py::<test_name> -v`, then the full suite.
- **New code without tests**: that's a failure too — every behavior change ships with tests (see `.claude/rules/style-and-tests.md` for the stubbing patterns to reuse).
- **Format diff**: `just fmt` (ruff check --fix + ruff format), never hand-format.

## Optional deeper checks

- Graph wiring smoke test (no server needed): `uv run python -c "from agents.graph import graph; print(graph.get_graph().draw_ascii())"`
- UI-touching changes: `just web-test` (Playwright, all backend calls mocked — no server/model needed).
- Live smoke test only if asked: `just dev`, hit `GET /health` — works with an empty `.env` bar `OLLAMA_API_KEY` via the Ollama Cloud fallback.
- Golden-set evals only if asked (real model calls, slow): `just eval` — gated on `CRITERION_THRESHOLDS` in `evals/__main__.py`; runs post-merge in CI, not on PRs.

## Report

State results plainly: what ran, what failed, what you fixed. Never report green without having run the commands.
