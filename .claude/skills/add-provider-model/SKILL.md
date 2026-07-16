---
name: add-provider-model
description: Add or change an LLM provider or model in the gateway's fallback chains and tier routing. Use when asked to add a provider (e.g. Mistral), add a model, reorder fallbacks, or retune which tier/task uses which model.
---

# Add / change a provider or model

All routing is config + two enums. Never type a raw `"provider:model"` string outside enum-composed settings defaults (`ai_gateway/settings.py`'s `model_chains`, keyed by `ModelChainName` — `light`/`standard`/`heavy`/`escalation`/`router`/`default`, the single dict every fallback chain in the gateway is declared in).

## Add a model (existing provider)

1. Add it to the `Model` enum (`src/ai_gateway/models.py`). Note: OpenAI models are routed through OpenRouter, so their ids are vendor slugs (`Model.GPT_4O = "openai/gpt-4o"`).
2. Declare its tool/vision support in `MODEL_CAPABILITIES` (`src/ai_gateway/models.py`) if it deviates from the defaults: tool-calling is assumed supported unless the model's capability set omits `ModelCapability.TOOLS` (tiny local models); vision is assumed unsupported unless the set includes `ModelCapability.VISION` — image-bearing calls skip models that don't declare it.
3. Add a pricing entry to `MODEL_PRICING_USD_PER_MILLION` (`src/ai_gateway/pricing.py`), else traces report cost `None`.
4. Place it in chains: `Settings.model_chains` (`src/ai_gateway/settings.py`) — pick the `ModelChainName` key(s) that fit its strength/cost (`light`/`standard`/`heavy`, and/or `escalation`/`router`/`default`). First entry = primary.

## Add a provider

1. Add to the `Provider` enum (`src/ai_gateway/providers.py`).
2. Add its API-key field to `Settings` and map it in `PROVIDER_KEY_FIELDS` (`src/ai_gateway/client_factory.py`). Providers with no key configured are skipped automatically (`model_selection.py`) — keep that invariant.
3. Provider-specific client kwargs (base_url quirks, api_key wiring, thinking kwargs) go in `client_factory.build_chat_model`, nowhere else — `AIGateway._client` is only a memoizing wrapper around it. If the provider has an extended-thinking mode, add a branch to `thinking_kwargs` (`src/ai_gateway/thinking.py`).
4. Dependencies: add an optional extra in `pyproject.toml` (mirror `[project.optional-dependencies] anthropic/google`), then `uv sync --extra <name>`. **Exception:** providers speaking the OpenAI wire format need no new extra — remap them onto `langchain-openai` with a custom base URL in `build_chat_model`, like Alibaba/DashScope (`client_factory.py`).
5. Add the key to `.env.example` and the provider to the fallback-order text in `CLAUDE.md`/`README.md`.

## Retune task routing (no code change — say so instead of editing)

- Task strength: `TASK_WEIGHTS='{"chat": "heavy"}'`
- Any chain (tier or bespoke): `MODEL_CHAINS='{"heavy": ["openai:openai/gpt-4o"]}'` (OpenAI ids are OpenRouter vendor slugs) — overriding one key replaces just that chain, the rest keep their defaults
- Bespoke per-task chain: `TASK_MODEL_CHAINS='{"chat": ["ollama:qwen3:4b"]}'`
- Weight escalation threshold: `WEIGHT_ESCALATION_TOKEN_THRESHOLD=1000`

## Tests

Chain/fallback behavior is covered by `tests/test_gateway.py` patterns (`FakeClient`, `make_gateway`). Add a case if you introduced new skip/branch logic — credential/tool/vision filtering lives in `src/ai_gateway/model_selection.py`; pure chain reordering needs no new test.

## Gate

`uv run pytest -q && uv run ruff check . && uv run ruff format --check .` — and confirm the empty-`.env` path still falls through to Ollama.
