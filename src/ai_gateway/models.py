"""Supported model names, one per provider in the default chain, plus every
other per-model fact the gateway needs at call time — tool/vision support
(`MODEL_CAPABILITIES`), context window (`MODEL_CONTEXT_WINDOW`), and max
completion tokens (`MODEL_MAX_COMPLETION_TOKENS`) — kept in one place instead
of scattered sibling modules.

`Model` is kept separate from `Provider` so a model id is always composed as
`Provider.X.model_id(Model.Y)` — no raw model-name string typed into settings
or call sites. Pricing (`MODEL_PRICING_USD_PER_MILLION`) stays in its own
`pricing.py` since it's cost accounting, not a call-time selection input.
"""

from enum import Enum

from pkg.utils import parse_model_id


class Model(str, Enum):
    # OpenRouter vendor slugs (see Provider.OPENROUTER, Settings.openrouter_base_url).
    # For OpenAI's own endpoint (Provider.OPENAI) these would be the bare
    # names "gpt-4o-mini" / "gpt-4o".
    GPT_4O_MINI = "openai/gpt-4o-mini"
    GPT_4O = "openai/gpt-4o"
    CLAUDE_HAIKU_4_5 = "claude-haiku-4-5"
    CLAUDE_SONNET_4_5 = "claude-sonnet-4-5"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_2_5_FLASH_LITE = "google/gemini-2.5-flash-lite"
    QWEN3_4B = "qwen3:4b"
    QWEN_TURBO = "qwen-turbo"
    QWEN_PLUS = "qwen-plus-latest"
    QWEN_MAX = "qwen-max"

    # Alibaba Model Studio / DashScope (Provider.ALIBABA) — the wide Qwen
    # catalog beyond the three ids above. These are stacked several-deep in
    # each chain's tail rather than represented by one entry per tier because
    # Model Studio grants a *per-model* free quota (1M tokens each, ~70
    # proprietary models, 90 days from activation, International/Singapore
    # endpoint only — https://www.alibabacloud.com/help/en/model-studio/new-free-quota).
    # So an exhausted quota on one id is a per-model limit, not a provider
    # outage: falling through to a sibling Qwen model recovers a fresh 1M
    # grant, which is exactly what the chain tail is for. That per-model
    # (not per-family) grant is also why the pricier flagships are worth
    # listing at all — they're free until their own quota runs out.
    #
    # Only undated aliases are listed. Model Studio also exposes dated
    # snapshots of most of these (qwen3.7-max-2026-05-20, qwen-plus-2025-09-11,
    # ...) which behave identically to the alias, so pinning them would
    # double the enum for no capability gain — same "favor the provider's
    # documented default id over a dated snapshot" call made for MISTRAL_LARGE
    # below. Translation (qwen-mt-*), video (wan2.2-*), roleplay
    # (*-character), and OCR-only (qwen-vl-ocr) ids are deliberately absent:
    # none can serve a chat/RAG task.
    QWEN_FLASH = "qwen-flash"
    QWEN3_7_MAX = "qwen3.7-max"
    QWEN3_7_PLUS = "qwen3.7-plus"
    QWEN3_6_PLUS = "qwen3.6-plus"
    QWEN3_6_FLASH = "qwen3.6-flash"
    QWEN3_6_27B = "qwen3.6-27b"
    QWEN3_6_35B_A3B = "qwen3.6-35b-a3b"
    QWEN3_5_PLUS = "qwen3.5-plus"
    QWEN3_5_FLASH = "qwen3.5-flash"
    QWEN3_5_27B = "qwen3.5-27b"
    QWEN3_5_35B_A3B = "qwen3.5-35b-a3b"
    QWEN3_5_397B_A17B = "qwen3.5-397b-a17b"
    QWEN3_5_122B_A10B = "qwen3.5-122b-a10b"
    QWEN3_MAX = "qwen3-max"
    QWEN3_MAX_PREVIEW = "qwen3-max-preview"
    QWEN3_7_MAX_PREVIEW = "qwen3.7-max-preview"
    QWEN3_6_MAX_PREVIEW = "qwen3.6-max-preview"
    QWEN3_235B_A22B = "qwen3-235b-a22b"
    QWEN3_235B_A22B_INSTRUCT_2507 = "qwen3-235b-a22b-instruct-2507"
    QWEN3_235B_A22B_THINKING_2507 = "qwen3-235b-a22b-thinking-2507"
    QWEN3_30B_A3B = "qwen3-30b-a3b"
    QWEN3_30B_A3B_INSTRUCT_2507 = "qwen3-30b-a3b-instruct-2507"
    QWEN3_30B_A3B_THINKING_2507 = "qwen3-30b-a3b-thinking-2507"
    QWEN3_NEXT_80B_INSTRUCT = "qwen3-next-80b-a3b-instruct"
    QWEN3_NEXT_80B_THINKING = "qwen3-next-80b-a3b-thinking"
    QWEN3_32B = "qwen3-32b"
    QWEN3_14B = "qwen3-14b"
    QWEN3_8B = "qwen3-8b"
    QWQ_PLUS = "qwq-plus"
    # DeepSeek served on Model Studio (same OpenAI-wire endpoint as the Qwen
    # ids above, so Provider.ALIBABA reaches them) — distinct from this file's
    # HYPERBOLIC_DEEPSEEK_V3/SAMBANOVA_DEEPSEEK_V3_1 entries, which are other
    # hosts' builds of older DeepSeek releases.
    ALIBABA_DEEPSEEK_V3_2 = "deepseek-v3.2"
    ALIBABA_DEEPSEEK_V4_FLASH = "deepseek-v4-flash"
    ALIBABA_DEEPSEEK_V4_PRO = "deepseek-v4-pro"
    # Vision-capable ("-vl-") Qwen variants — the only Alibaba models that
    # accept an image block, so these are what an image-bearing call narrows
    # to (see MODEL_CAPABILITIES; the text-only ids above are filtered out).
    QWEN3_VL_PLUS = "qwen3-vl-plus"
    QWEN3_VL_FLASH = "qwen3-vl-flash"
    QWEN3_VL_235B_A22B_INSTRUCT = "qwen3-vl-235b-a22b-instruct"
    QWEN3_VL_235B_A22B_THINKING = "qwen3-vl-235b-a22b-thinking"
    QWEN_VL_PLUS = "qwen-vl-plus"
    QWEN_VL_MAX = "qwen-vl-max"
    # QvQ (not QwQ) — the vision-capable sibling of the qwq-* reasoners.
    QVQ_MAX = "qvq-max"
    # Qwen3-Coder on Model Studio. Kept because these are strong general
    # tool-calling models, not just code completion — the same reason
    # OLLAMA_QWEN3_CODER_480B_CLOUD holds a router/chat slot below.
    QWEN3_CODER_PLUS = "qwen3-coder-plus"
    QWEN3_CODER_FLASH = "qwen3-coder-flash"
    QWEN3_CODER_NEXT = "qwen3-coder-next"
    QWEN3_CODER_480B_A35B_INSTRUCT = "qwen3-coder-480b-a35b-instruct"

    # Ollama Cloud (https://ollama.com) — hosted models too large to run on
    # local hardware, reached via Provider.OLLAMA with Settings.ollama_base_url
    # pointed at ollama.com and an OLLAMA_API_KEY (see client_factory.py's
    # Ollama-specific auth). The last-resort fallback for every chain now that
    # local Ollama has been dropped. Text-only, tool-calling supported — both
    # match MODEL_CAPABILITIES' defaults, so no explicit entry needed there.
    OLLAMA_GPT_OSS_20B_CLOUD = "gpt-oss:20b-cloud"
    OLLAMA_GPT_OSS_120B_CLOUD = "gpt-oss:120b-cloud"
    # Qwen3-Coder on Ollama Cloud — the keyless STANDARD/HEAVY/escalation/
    # router fallback slot previously held by OLLAMA_GPT_OSS_120B_CLOUD.
    # DeepSeek-V3.1 (deepseek-v3.1:671b-cloud) was tried first — it's this
    # codebase's trusted strong-but-cheap tool/math reasoner elsewhere (leads
    # HEAVY/escalation via Hyperbolic) — but Ollama Cloud gates it behind a
    # paid subscription (403 "this model requires a subscription" even with a
    # valid OLLAMA_API_KEY), which breaks the free-tier-fallback guarantee
    # this slot exists for (see ADR 0001). Verified live against this repo's
    # actual gateway (uv run against ai_gateway.gateway.AIGateway.chat, no
    # test framework needed since nothing here touches the tutor-domain packages): on the
    # free tier, qwen3-coder:480b-cloud voluntarily called the right domain
    # tool 6/6 tries for both a math and a datetime prompt with no forced
    # tool_choice, and returned valid structured output 3/3 tries via
    # Ollama's "function_calling" method (the router's path) — gpt-oss:120b
    # matched it on structured output, but is what actually produced the
    # forced-escalation CI failures this swap fixes: it answered simple
    # math/date questions directly instead of voluntarily calling the tool.
    # That's what matters on this slot — Ollama silently ignores
    # tool_choice="required" (see chat_reply's round-0 nudge), so the model's
    # own willingness to call a tool is the only thing standing between it
    # and a forced-escalation fallback.
    OLLAMA_QWEN3_CODER_480B_CLOUD = "qwen3-coder:480b-cloud"
    # Embedding model (not a chat model — used only via ai_gateway.embeddings,
    # never in a chat-completion model chain). A sentence-transformers model
    # run in-process via Provider.HUGGINGFACE_EMBED; 384-dim output, matching
    # storages.postgres.models.EMBEDDING_DIM.
    MINILM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"

    # AnyAPI (https://anyapi.ai) vendor slugs — an OpenAI-wire-format
    # aggregator (see Provider.ANYAPI), used to fill the Anthropic/Google
    # slots in the fallback chains with one key when native ANTHROPIC_API_KEY/
    # GOOGLE_API_KEY aren't configured.
    ANYAPI_CLAUDE_HAIKU_4_5 = "anthropic/claude-haiku-4.5"
    ANYAPI_CLAUDE_SONNET_5 = "anthropic/claude-sonnet-5"
    ANYAPI_GEMINI_2_5_FLASH = "google/gemini-2.5-flash"
    ANYAPI_GEMINI_2_5_PRO = "google/gemini-2.5-pro"
    # Free-tier vision-capable model on AnyAPI — the last-resort vision
    # fallback, since Ollama's qwen3:4b (the free last-resort for everything
    # else) is text-only.
    ANYAPI_GEMMA_4_26B_FREE = "google/gemma-4-26b-a4b-it:free"

    # Groq (https://console.groq.com/docs/models) — fast open-weight models
    # served on Groq's own inference hardware, OpenAI-wire-format (see
    # Provider.GROQ). Text-only (no vision), tool-calling supported — both
    # match MODEL_CAPABILITIES' defaults, so no explicit entry needed there.
    GROQ_LLAMA_3_1_8B = "llama-3.1-8b-instant"
    GROQ_LLAMA_3_3_70B = "llama-3.3-70b-versatile"
    GROQ_GPT_OSS_120B = "openai/gpt-oss-120b"

    # Hyperbolic (https://hyperbolic.ai) — a GPU-cloud host serving
    # open-weight models at low cost, OpenAI-wire-format (see
    # Provider.HYPERBOLIC). Text-only (no vision), tool-calling supported —
    # both match MODEL_CAPABILITIES' defaults, so no explicit entry needed.
    HYPERBOLIC_LLAMA_3_1_8B = "meta-llama/Llama-3.1-8B-Instruct"
    HYPERBOLIC_LLAMA_3_3_70B = "meta-llama/Llama-3.3-70B-Instruct"
    HYPERBOLIC_DEEPSEEK_V3 = "deepseek-ai/DeepSeek-V3"

    # Cerebras (https://cerebras.ai) — wafer-scale-inference host, OpenAI-wire-
    # format (see Provider.CEREBRAS). Free-tier keys are tightly rate-limited
    # (verified live: 5 req/min, 30k tokens/min), so these are placed as
    # mid-chain fallbacks, never a primary. All three confirmed live against
    # GET https://api.cerebras.ai/v1/models with this repo's own
    # CEREBRAS_API_KEY — that endpoint is the full catalog for this key, no
    # other Cerebras chat model is reachable without a dedicated-endpoint
    # contract. Tool-calling and `response_format: json_schema` both verified
    # live on every model below (no client_factory.structured_output_method
    # override needed, unlike Ollama/Groq/Alibaba).
    CEREBRAS_GPT_OSS_120B = "gpt-oss-120b"
    CEREBRAS_ZAI_GLM_4_7 = "zai-glm-4.7"
    # Preview model; the only Cerebras model that declared vision support
    # live (image_tokens field in usage) — see MODEL_CAPABILITIES.
    CEREBRAS_GEMMA_4_31B = "gemma-4-31b"

    # SambaNova Cloud (https://cloud.sambanova.ai) — wafer-scale RDU-inference
    # host, OpenAI-wire-format (see Provider.SAMBANOVA). Production-tier model
    # ids from https://docs.sambanova.ai/docs/en/models/sambacloud-models;
    # text-only (no vision), tool-calling assumed supported — both match
    # MODEL_CAPABILITIES' defaults, so no explicit entry needed (unverified
    # live against this repo's own key, unlike Cerebras above — no key was
    # available while adding this provider). SambaNova's own catalog also
    # lists "gpt-oss-120b" as an identical wire id to Cerebras' entry above —
    # reuse Model.CEREBRAS_GPT_OSS_120B for that one rather than a colliding
    # second enum member of the same value (Provider.SAMBANOVA.model_id(...)
    # still composes the correct "sambanova:gpt-oss-120b" id).
    SAMBANOVA_DEEPSEEK_V3_1 = "DeepSeek-V3.1"
    SAMBANOVA_LLAMA_3_3_70B = "Meta-Llama-3.3-70B-Instruct"

    # Mistral (https://docs.mistral.ai/models/overview) — native
    # langchain-mistralai integration via Provider.MISTRAL. "-latest" aliases
    # are Mistral's own stable pointers (they move to a new dated snapshot
    # server-side), used elsewhere in this file's style of favoring a
    # provider's documented default id over pinning a dated snapshot.
    MISTRAL_LARGE = "mistral-large-latest"
    MISTRAL_SMALL = "mistral-small-latest"

    # Cloudflare Workers AI (https://developers.cloudflare.com/workers-ai/models/)
    # — reached via Provider.CLOUDFLARE's OpenAI-compatible endpoint. Ids use
    # Cloudflare's "@cf/<vendor>/<model>" catalog format, confirmed live
    # against https://developers.cloudflare.com/workers-ai/models/. Text-only,
    # tool-calling supported — both match MODEL_CAPABILITIES' defaults.
    CLOUDFLARE_LLAMA_3_3_70B = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    CLOUDFLARE_GPT_OSS_120B = "@cf/openai/gpt-oss-120b"

    def __str__(self) -> str:
        return self.value


class ModelCapability(str, Enum):
    TOOLS = "tools"
    VISION = "vision"


# Per-model capability declarations, one set per model that deviates from the
# defaults below. A model absent from this dict (or missing a capability from
# its set) falls back to: tool-calling assumed supported (broadly true across
# providers, so "assume capable, list exceptions" is safe), vision assumed
# unsupported (the exception among today's configured models — Ollama's
# qwen3:4b and Alibaba's qwen-turbo/plus/max are text-only chat models; only
# their separate unlisted "-vl-" variants see images) — see
# model_selection.supports_tools/supports_vision.
MODEL_CAPABILITIES: dict[Model, frozenset[ModelCapability]] = {
    Model.GPT_4O_MINI: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.GPT_4O: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.CLAUDE_HAIKU_4_5: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.CLAUDE_SONNET_4_5: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.GEMINI_2_5_FLASH: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.GEMINI_2_5_PRO: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.GEMINI_2_5_FLASH_LITE: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.ANYAPI_CLAUDE_HAIKU_4_5: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.ANYAPI_CLAUDE_SONNET_5: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.ANYAPI_GEMINI_2_5_FLASH: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.ANYAPI_GEMINI_2_5_PRO: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.ANYAPI_GEMMA_4_26B_FREE: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.CEREBRAS_GEMMA_4_31B: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    # Alibaba's "-vl-" variants — the only image-capable models in the Qwen
    # catalog; every other Alibaba id above stays on the text-only default.
    Model.QWEN3_VL_PLUS: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.QWEN3_VL_FLASH: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.QWEN3_VL_235B_A22B_INSTRUCT: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    Model.QWEN3_VL_235B_A22B_THINKING: frozenset({ModelCapability.TOOLS, ModelCapability.VISION}),
    # The qwen-vl-*/qvq-* generation predates Qwen3's tool-calling support —
    # vision only, so an image-bearing call that also binds tools skips these.
    Model.QWEN_VL_PLUS: frozenset({ModelCapability.VISION}),
    Model.QWEN_VL_MAX: frozenset({ModelCapability.VISION}),
    Model.QVQ_MAX: frozenset({ModelCapability.VISION}),
}

# Rough estimate (English text averages ~4 chars/token) used only to filter
# the candidate chain by context window below, never for billing — see
# pricing.py for cost, which relies on provider-reported usage instead.
CHARS_PER_TOKEN_ESTIMATE = 4

# Provider-published context windows (input tokens), current as of each
# model's own docs — not auto-updated when a provider changes it. Used to
# filter the candidate chain down to models whose window can fit an estimated
# prompt size — see model_selection.fits_context_window. A model with no
# entry here is assumed to fit (no window enforced), same "assume capable
# unless declared otherwise" default MODEL_CAPABILITIES uses for tool-calling.
MODEL_CONTEXT_WINDOW: dict[Model, int] = {
    Model.GPT_4O_MINI: 128_000,
    Model.GPT_4O: 128_000,
    Model.CLAUDE_HAIKU_4_5: 200_000,
    Model.CLAUDE_SONNET_4_5: 200_000,
    Model.GEMINI_2_5_FLASH: 1_048_576,
    Model.GEMINI_2_5_PRO: 1_048_576,
    Model.GEMINI_2_5_FLASH_LITE: 1_048_576,
    Model.QWEN3_4B: 32_768,
    Model.QWEN_TURBO: 1_000_000,
    Model.QWEN_PLUS: 131_072,
    Model.QWEN_MAX: 32_768,
    Model.ANYAPI_CLAUDE_HAIKU_4_5: 200_000,
    Model.ANYAPI_CLAUDE_SONNET_5: 200_000,
    Model.ANYAPI_GEMINI_2_5_FLASH: 1_048_576,
    Model.ANYAPI_GEMINI_2_5_PRO: 1_048_576,
    Model.ANYAPI_GEMMA_4_26B_FREE: 262_144,
    Model.GROQ_LLAMA_3_1_8B: 131_072,
    Model.GROQ_LLAMA_3_3_70B: 131_072,
    Model.GROQ_GPT_OSS_120B: 131_072,
    Model.OLLAMA_GPT_OSS_20B_CLOUD: 131_072,
    Model.OLLAMA_GPT_OSS_120B_CLOUD: 131_072,
    Model.OLLAMA_QWEN3_CODER_480B_CLOUD: 131_072,
    Model.HYPERBOLIC_LLAMA_3_1_8B: 131_072,
    Model.HYPERBOLIC_LLAMA_3_3_70B: 131_072,
    Model.HYPERBOLIC_DEEPSEEK_V3: 131_072,
    Model.CEREBRAS_GPT_OSS_120B: 131_072,
    Model.CEREBRAS_ZAI_GLM_4_7: 128_000,
    Model.CEREBRAS_GEMMA_4_31B: 128_000,
    Model.SAMBANOVA_DEEPSEEK_V3_1: 128_000,
    Model.SAMBANOVA_LLAMA_3_3_70B: 128_000,
    Model.MISTRAL_LARGE: 131_072,
    Model.MISTRAL_SMALL: 131_072,
    Model.CLOUDFLARE_LLAMA_3_3_70B: 131_072,
    Model.CLOUDFLARE_GPT_OSS_120B: 131_072,
    # Alibaba / Model Studio. Windows are the published figures for each
    # model's weights, which are host-independent — so they're taken from a
    # machine-readable catalog (OpenRouter's /api/v1/models, which serves the
    # same builds) rather than Model Studio's docs, whose per-model spec
    # tables aren't published in one place. Pricing is host-specific and is
    # handled separately in pricing.py.
    Model.QWEN_FLASH: 1_000_000,
    Model.QWEN3_7_MAX: 1_000_000,
    Model.QWEN3_7_PLUS: 1_000_000,
    Model.QWEN3_6_PLUS: 1_000_000,
    Model.QWEN3_6_FLASH: 1_000_000,
    Model.QWEN3_6_27B: 262_144,
    Model.QWEN3_6_35B_A3B: 262_144,
    Model.QWEN3_5_PLUS: 1_000_000,
    Model.QWEN3_5_FLASH: 1_000_000,
    Model.QWEN3_5_27B: 262_144,
    Model.QWEN3_5_35B_A3B: 262_144,
    Model.QWEN3_5_397B_A17B: 262_144,
    Model.QWEN3_5_122B_A10B: 262_144,
    Model.QWEN3_MAX: 262_144,
    Model.QWEN3_MAX_PREVIEW: 262_144,
    Model.QWEN3_7_MAX_PREVIEW: 1_000_000,
    Model.QWEN3_6_MAX_PREVIEW: 262_144,
    Model.QWEN3_235B_A22B: 131_072,
    Model.QWEN3_235B_A22B_INSTRUCT_2507: 262_144,
    Model.QWEN3_235B_A22B_THINKING_2507: 262_144,
    Model.QWEN3_30B_A3B: 131_072,
    Model.QWEN3_30B_A3B_INSTRUCT_2507: 262_144,
    Model.QWEN3_30B_A3B_THINKING_2507: 131_072,
    Model.QWEN3_NEXT_80B_INSTRUCT: 262_144,
    Model.QWEN3_NEXT_80B_THINKING: 262_144,
    Model.QWEN3_32B: 131_072,
    Model.QWEN3_14B: 131_072,
    Model.QWEN3_8B: 131_072,
    Model.QWQ_PLUS: 131_072,
    Model.ALIBABA_DEEPSEEK_V3_2: 163_840,
    Model.ALIBABA_DEEPSEEK_V4_FLASH: 1_048_576,
    Model.ALIBABA_DEEPSEEK_V4_PRO: 1_048_576,
    Model.QWEN3_VL_PLUS: 262_144,
    Model.QWEN3_VL_FLASH: 262_144,
    Model.QWEN3_VL_235B_A22B_INSTRUCT: 131_072,
    Model.QWEN3_VL_235B_A22B_THINKING: 131_072,
    Model.QWEN_VL_PLUS: 131_072,
    Model.QWEN_VL_MAX: 131_072,
    Model.QVQ_MAX: 131_072,
    Model.QWEN3_CODER_PLUS: 1_000_000,
    Model.QWEN3_CODER_FLASH: 1_000_000,
    Model.QWEN3_CODER_NEXT: 262_144,
    Model.QWEN3_CODER_480B_A35B_INSTRUCT: 1_048_576,
}


def estimate_tokens(chars: int) -> int:
    return chars // CHARS_PER_TOKEN_ESTIMATE


def model_enum_or_none(model_id: str) -> Model | None:
    """The `Model` for a `<provider>:<model>` id, or None when the model part
    isn't a recognized enum member — callers then fall back to their "assume
    capable / unpriced / unbounded" defaults instead of raising."""
    _, model = parse_model_id(model_id)
    try:
        return Model(model)
    except ValueError:
        return None


# Provider-published max completion (output) tokens per model — distinct from
# MODEL_CONTEXT_WINDOW above, which bounds input. Used to clamp a caller's
# `max_tokens` down to what the model can actually generate (a fallback chain
# may mix models with very different ceilings behind one `max_tokens` value)
# and, when a call leaves `max_tokens` unset, as the conservative output
# reserve for the context-window fit check — see
# model_selection.clamp_max_tokens/fits_context_window. A model with no entry
# here is assumed unbounded (no clamp, no reserve beyond what the caller asks).
MODEL_MAX_COMPLETION_TOKENS: dict[Model, int] = {
    Model.GPT_4O_MINI: 16_384,
    Model.GPT_4O: 16_384,
    Model.CLAUDE_HAIKU_4_5: 64_000,
    Model.CLAUDE_SONNET_4_5: 64_000,
    Model.GEMINI_2_5_FLASH: 65_536,
    Model.GEMINI_2_5_PRO: 65_536,
    Model.GEMINI_2_5_FLASH_LITE: 65_536,
    Model.QWEN3_4B: 8_192,
    Model.QWEN_TURBO: 8_192,
    Model.QWEN_PLUS: 8_192,
    Model.QWEN_MAX: 8_192,
    Model.ANYAPI_CLAUDE_HAIKU_4_5: 64_000,
    Model.ANYAPI_CLAUDE_SONNET_5: 64_000,
    Model.ANYAPI_GEMINI_2_5_FLASH: 65_536,
    Model.ANYAPI_GEMINI_2_5_PRO: 65_536,
    Model.ANYAPI_GEMMA_4_26B_FREE: 32_768,
    Model.GROQ_LLAMA_3_1_8B: 8_192,
    Model.GROQ_LLAMA_3_3_70B: 8_192,
    Model.GROQ_GPT_OSS_120B: 8_192,
    Model.OLLAMA_GPT_OSS_20B_CLOUD: 8_192,
    Model.OLLAMA_GPT_OSS_120B_CLOUD: 8_192,
    Model.OLLAMA_QWEN3_CODER_480B_CLOUD: 8_192,
    Model.HYPERBOLIC_LLAMA_3_1_8B: 8_192,
    Model.HYPERBOLIC_LLAMA_3_3_70B: 8_192,
    Model.HYPERBOLIC_DEEPSEEK_V3: 8_192,
    Model.CEREBRAS_GPT_OSS_120B: 8_192,
    Model.CEREBRAS_ZAI_GLM_4_7: 8_192,
    Model.CEREBRAS_GEMMA_4_31B: 8_192,
    Model.SAMBANOVA_DEEPSEEK_V3_1: 8_192,
    Model.SAMBANOVA_LLAMA_3_3_70B: 8_192,
    Model.MISTRAL_LARGE: 8_192,
    Model.MISTRAL_SMALL: 8_192,
    Model.CLOUDFLARE_LLAMA_3_3_70B: 8_192,
    Model.CLOUDFLARE_GPT_OSS_120B: 8_192,
    # Alibaba / Model Studio, same catalog source as MODEL_CONTEXT_WINDOW
    # above. Unlike the pre-existing qwen-turbo/plus/max entries (8_192, from
    # the older Qwen generation), the Qwen3+ models publish much larger output
    # ceilings — kept at their real values rather than flattened to 8_192,
    # since this dict is also the output reserve subtracted from the context
    # window when a call leaves max_tokens unset (fits_context_window).
    Model.QWEN_FLASH: 32_768,
    Model.QWEN3_7_MAX: 65_536,
    Model.QWEN3_7_PLUS: 65_536,
    Model.QWEN3_6_PLUS: 65_536,
    Model.QWEN3_6_FLASH: 65_536,
    Model.QWEN3_6_27B: 65_536,
    Model.QWEN3_6_35B_A3B: 65_536,
    Model.QWEN3_5_PLUS: 65_536,
    Model.QWEN3_5_FLASH: 65_536,
    Model.QWEN3_5_27B: 65_536,
    Model.QWEN3_5_35B_A3B: 65_536,
    Model.QWEN3_5_397B_A17B: 65_536,
    Model.QWEN3_5_122B_A10B: 65_536,
    Model.QWEN3_MAX: 32_768,
    Model.QWEN3_MAX_PREVIEW: 32_768,
    Model.QWEN3_7_MAX_PREVIEW: 65_536,
    Model.QWEN3_6_MAX_PREVIEW: 65_536,
    Model.QWEN3_235B_A22B: 8_192,
    Model.QWEN3_235B_A22B_INSTRUCT_2507: 16_384,
    Model.QWEN3_235B_A22B_THINKING_2507: 32_768,
    Model.QWEN3_30B_A3B: 8_192,
    Model.QWEN3_30B_A3B_INSTRUCT_2507: 32_768,
    Model.QWEN3_30B_A3B_THINKING_2507: 32_768,
    Model.QWEN3_NEXT_80B_INSTRUCT: 65_536,
    Model.QWEN3_NEXT_80B_THINKING: 32_768,
    Model.QWEN3_32B: 16_384,
    Model.QWEN3_14B: 8_192,
    Model.QWEN3_8B: 8_192,
    Model.QWQ_PLUS: 32_768,
    Model.ALIBABA_DEEPSEEK_V3_2: 65_536,
    Model.ALIBABA_DEEPSEEK_V4_FLASH: 65_536,
    Model.ALIBABA_DEEPSEEK_V4_PRO: 65_536,
    Model.QWEN3_VL_PLUS: 32_768,
    Model.QWEN3_VL_FLASH: 32_768,
    Model.QWEN3_VL_235B_A22B_INSTRUCT: 32_768,
    Model.QWEN3_VL_235B_A22B_THINKING: 32_768,
    Model.QWEN_VL_PLUS: 8_192,
    Model.QWEN_VL_MAX: 8_192,
    Model.QVQ_MAX: 8_192,
    Model.QWEN3_CODER_PLUS: 65_536,
    Model.QWEN3_CODER_FLASH: 65_536,
    Model.QWEN3_CODER_NEXT: 65_536,
    Model.QWEN3_CODER_480B_A35B_INSTRUCT: 65_536,
}
