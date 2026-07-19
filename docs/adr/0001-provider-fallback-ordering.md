# 0001 — Provider fallback ordering

## Context

Every task is cloud-first with a fallback chain across providers. The order is not arbitrary.

## Decision

Default chain order: OpenRouter → Hyperbolic → Groq → Cerebras → AnyAPI → Ollama Cloud → Alibaba → GitHub Models.

- **Hyperbolic** is a low-cost GPU-cloud host for open-weight models; **Groq** is fast open-weight; **Cerebras** is a wafer-scale-inference host (gpt-oss-120b, GLM, Gemma) with a free but tightly rate-limited tier (5 req/min); **AnyAPI** is a unified gateway to OpenAI/Anthropic/Google; **Ollama Cloud** has a free tier (`OLLAMA_API_KEY`); **Alibaba** is DashScope/Qwen; **GitHub Models** is a free-tier OpenAI/Meta/Microsoft catalog.
- Cerebras sits **after** Groq/Hyperbolic (its per-minute request cap is far tighter than either) and **before** AnyAPI/Ollama/Alibaba/GitHub — a mid-chain fallback, never a primary.
- The most rate-limit-prone providers (GitHub Models' free tier, Alibaba's structured-output quirks, Cerebras' free tier) are placed **last** (Cerebras) or **last of all** (GitHub/Alibaba) to spread load away from them.
- CI's `eval` job has **only** `OLLAMA_API_KEY` configured, so keeping the free/quirky providers late avoids conflicting with it.
- With no keys at all, every chain (default and per-tier) still falls through to an Ollama Cloud `gpt-oss:*-cloud` model at the end — the stack runs on Ollama Cloud's free tier before adding any provider keys.

## Consequences

- Local Ollama is in **no** default chain — dropped as too weak a fallback. A developer can still run fully offline by starting an Ollama server themselves and pointing `OLLAMA_API_URL` at it (`http://localhost:11434`); there is no `just` recipe for it, since the one that existed served the (now removed) Ollama embedding backend.
- Reordering is config (`MODEL_CHAINS`, one JSON dict keyed by chain name — `light`/`standard`/`heavy`/`router`/`default`), not code. Preserve the "quirky/free providers last" and "works with only `OLLAMA_API_KEY`" invariants when editing.
