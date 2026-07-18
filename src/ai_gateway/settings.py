"""Application settings loaded from environment / .env file."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.model_tier import ModelChainName
from ai_gateway.models import Model
from ai_gateway.providers import Provider

# Ollama Cloud's own host — the default ollama_base_url below, and also the
# marker client_factory.has_credentials uses to tell "cloud" (needs
# OLLAMA_API_KEY) apart from "self-hosted" (needs nothing) Ollama.
OLLAMA_CLOUD_BASE_URL = "https://ollama.com"


def _default_model_chains() -> dict[ModelChainName, list[str]]:
    """Every fallback chain in the gateway, in one place, keyed by
    `ModelChainName` — the single knob (env `MODEL_CHAINS`) instead of one
    env var per chain. `RagSettings.model_chain_for` looks a chain up by
    `ModelTier` (LIGHT/STANDARD/HEAVY resolve here directly, since a
    `ModelTier` member compares/hashes equal to the `ModelChainName` member
    of the same name); ESCALATION/ROUTER are looked up the same way via
    `RagSettings.task_model_chains`' defaults, kept here rather than in
    RagSettings so no feature-layer file references a Model/Provider name
    (see the architecture rule "feature libraries must not know model names
    at all"). DEFAULT is what any task/tier with no chain of its own falls
    back to (see `Settings._default_to_standard`) and what `candidate_models`
    uses when no `model_chain` is passed explicitly.

    LIGHT/STANDARD/HEAVY are differentiated by a real cost/strength FLOOR —
    the tiers used to be nearly identical, which defeated the point of
    routing tasks by weight. The dividing line is what a chain is *allowed
    to fall to*, not just its primary. Each tier is tuned for its actual
    consumer (the task(s) that resolve to it — ESCALATION/ROUTER have their
    own chains below, so they're not sized against any tier's consumers):
      LIGHT    — MEMORY (rolling chat-history summarization) only. A cheap
                 compression task, so it leads with the cheapest capable
                 model (Gemini Flash Lite); no weak 8B models, keyless Ollama
                 + free-vision tail like the others. SambaNova/Mistral/
                 Cloudflare/GitHub Models sit between Hyperbolic and
                 the keyless Ollama entry (same reused per-provider model as
                 their STANDARD-tier slot) for the same provider-diversity
                 reason as ROUTER — a cheap, high-frequency task shouldn't
                 collapse to the free-tier tail just because one provider is
                 rate-limited.
      STANDARD — CHAT, HINT, JUDGE. The workhorse quality tier: solid general
                 reasoning, floor of Flash / Haiku / 70B / DeepSeek.
      HEAVY    — SOLUTION (worked solutions) only. Leads GPT-4o, then
                 *strong-but-cheap math* models (DeepSeek-V3, gpt-oss-120b)
                 deliberately AHEAD of the pricier flagships (Sonnet, Gemini
                 Pro): DeepSeek-V3 is an excellent math reasoner at ~1/15th
                 Sonnet's price, so for a math tutor that ordering is correct,
                 not a cost bug — the flagships remain as later fallbacks.
    No genuinely weak model (the old Llama-3.1-8B entries) appears in any of
    the three. Each Gemini slot also gets a native Provider.GOOGLE_GENAI entry
    (Model.GEMINI_2_5_FLASH in STANDARD, Model.GEMINI_2_5_PRO in HEAVY/
    ESCALATION) placed directly ahead of its ANYAPI_GEMINI_2_5_* counterpart —
    a direct Google AI Studio call skips AnyAPI's aggregator markup/hop, same
    "native provider wins when keyed, aggregator is the fallback" precedent as
    Cerebras/Groq/Hyperbolic vs. AnyAPI elsewhere in these chains. With no
    GOOGLE_API_KEY, has_credentials skips it and the chain behaves exactly as
    before (falls straight to AnyAPI's Gemini slug). Within a tier the
    ordering rules are unchanged: cloud-first;
    providers interleaved so a single provider's outage/rate-limit falls
    through to a different one (an OpenRouter 402 shouldn't skip straight to
    another OpenRouter entry); Ollama Cloud kept ahead of Alibaba/GitHub
    (it's the only provider CI's eval job has a key for, so all-keys
    environments should load it before Alibaba/GitHub's tighter limits); and
    the free Gemma vision model closes every chain as the last-resort
    image-capable fallback (the Ollama Cloud gpt-oss models are text-only).

    ESCALATION drops ANYAPI_GEMMA_4_26B_FREE, the one entry in HEAVY that's a
    genuinely weak free-tier model rather than a strong model that's merely
    rate/credit-limited — every other HEAVY-tier task can tolerate landing on
    it as a last resort, but an escalation answer that "succeeds" on a weak
    model degrades silently (an incomplete/wrong derivation that still
    returns 200, unlike every model ahead of it in the chain, which at least
    fails loudly and falls through) — worse than the same question failing
    over to the next stronger entry instead.

    ROUTER fires on every chat turn (high-frequency, latency-sensitive) to do
    one trivial thing — pick a tool domain and rate confidence — so it leads
    with the cheapest fast capable classifier (Gemini Flash Lite) instead of
    STANDARD's gpt-4o-mini lead, drops the vision/free tail (the router only
    ever sees the query text, never an image), and keeps a short,
    provider-diverse fallback with the keyless Ollama-Cloud entry so routing
    still runs in CI's OLLAMA-only eval job. Hyperbolic, Cerebras, SambaNova,
    Mistral, Cloudflare, and GitHub Models sit between Groq and the
    terminal OpenRouter/Ollama entries (same per-provider model as their
    STANDARD-tier slot, reused rather than picking new ones) so a single
    provider's outage/rate-limit (e.g. Groq's daily TPD cap) doesn't collapse
    routing straight to the degraded escalation-only fallback (ADR 0002) —
    observed happening live when ROUTER's only 4 entries exhausted after one
    rate-limited provider and one connection failure. Ollama Cloud stays the
    last entry regardless of how many providers precede it — it's the one
    chain member guaranteed to work keyless-except-OLLAMA_API_KEY, which is
    what keeps routing alive in CI's OLLAMA-only eval job.

    qwen3-coder-480b (not 20b/gpt-oss) is the keyless Ollama-Cloud entry in
    STANDARD/HEAVY/ROUTER: RouterModule's reply is a structured RouterOutput,
    parsed via Ollama's "function_calling" method (see
    client_factory.structured_output_method). The 20B model unreliably
    honors that — it returns the verdict as free-form prose (e.g. `null,
    0.9`) with no tool call, which the gateway's structured-output guard
    rejects, forcing a fall-through and ultimately degrading the router to
    escalation-only (domain_matched=False) even for genuine compute
    questions, and silently ignores tool_choice="required" in the main chat
    loop too. qwen3-coder:480b-cloud (verified live, see
    Model.OLLAMA_QWEN3_CODER_480B_CLOUD) complies reliably instead. LIGHT
    keeps the 20b model — appropriate for its tier."""
    return {
        ModelChainName.LIGHT: [
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_LLAMA_3_3_70B),
            Provider.SAMBANOVA.model_id(Model.SAMBANOVA_LLAMA_3_3_70B),
            Provider.MISTRAL.model_id(Model.MISTRAL_SMALL),
            Provider.CLOUDFLARE.model_id(Model.CLOUDFLARE_LLAMA_3_3_70B),
            Provider.GITHUB.model_id(Model.GPT_4O_MINI),
            Provider.OLLAMA.model_id(Model.OLLAMA_GPT_OSS_20B_CLOUD),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
            # Alibaba tail — cheap/fast ids only, matching this tier. Stacked
            # rather than a single entry because Model Studio's free quota is
            # per model (see Model.QWEN3_7_MAX), so an exhausted id falls
            # through to a sibling's own fresh grant instead of leaving the
            # provider entirely.
            Provider.ALIBABA.model_id(Model.QWEN_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_5_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_6_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_30B_A3B_INSTRUCT_2507),
            Provider.ALIBABA.model_id(Model.QWEN3_CODER_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN_TURBO),
        ],
        ModelChainName.STANDARD: [
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_FLASH),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
            Provider.CEREBRAS.model_id(Model.CEREBRAS_GPT_OSS_120B),
            Provider.SAMBANOVA.model_id(Model.SAMBANOVA_LLAMA_3_3_70B),
            Provider.MISTRAL.model_id(Model.MISTRAL_SMALL),
            Provider.CLOUDFLARE.model_id(Model.CLOUDFLARE_LLAMA_3_3_70B),
            Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_HAIKU_4_5),
            Provider.OLLAMA.model_id(Model.OLLAMA_QWEN3_CODER_480B_CLOUD),
            Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_FLASH),
            # A second, keyed vision fallback (Cerebras' only vision-capable
            # model) ahead of the terminal free/keyless one below.
            Provider.CEREBRAS.model_id(Model.CEREBRAS_GEMMA_4_31B),
            # Terminal vision-only safety net (Ollama gpt-oss is text-only) —
            # a free/keyless image-capable fallback, reached only if every
            # keyed vision provider above fails; not a STANDARD-quality
            # choice, just the last resort for an image-bearing call.
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            # Alibaba tail — the "plus"-class workhorses, newest first. The
            # two "-vl-" entries are the only Alibaba models an image-bearing
            # call can narrow to (MODEL_CAPABILITIES), so they give this
            # provider vision coverage alongside the free/keyless Gemma above.
            Provider.ALIBABA.model_id(Model.QWEN3_7_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_6_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_5_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_NEXT_80B_INSTRUCT),
            Provider.ALIBABA.model_id(Model.QWEN3_235B_A22B_INSTRUCT_2507),
            Provider.ALIBABA.model_id(Model.ALIBABA_DEEPSEEK_V3_2),
            Provider.ALIBABA.model_id(Model.QWEN3_VL_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_VL_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN_PLUS),
        ],
        ModelChainName.HEAVY: [
            Provider.OPENROUTER.model_id(Model.GPT_4O),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
            Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
            Provider.CEREBRAS.model_id(Model.CEREBRAS_ZAI_GLM_4_7),
            Provider.SAMBANOVA.model_id(Model.SAMBANOVA_DEEPSEEK_V3_1),
            Provider.MISTRAL.model_id(Model.MISTRAL_LARGE),
            Provider.CLOUDFLARE.model_id(Model.CLOUDFLARE_GPT_OSS_120B),
            Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
            Provider.OLLAMA.model_id(Model.OLLAMA_QWEN3_CODER_480B_CLOUD),
            Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_PRO),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMMA_4_26B_FREE),
            # Alibaba tail — flagship/"max"-class ids and the strongest
            # reasoners in the catalog, since this tier's floor is quality.
            Provider.ALIBABA.model_id(Model.QWEN3_7_MAX),
            Provider.ALIBABA.model_id(Model.QWEN3_MAX),
            Provider.ALIBABA.model_id(Model.ALIBABA_DEEPSEEK_V4_PRO),
            Provider.ALIBABA.model_id(Model.QWEN3_5_397B_A17B),
            Provider.ALIBABA.model_id(Model.QWQ_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_CODER_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN3_VL_235B_A22B_INSTRUCT),
            Provider.ALIBABA.model_id(Model.QWEN_MAX),
        ],
        ModelChainName.ESCALATION: [
            Provider.OPENROUTER.model_id(Model.GPT_4O),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_DEEPSEEK_V3),
            Provider.GROQ.model_id(Model.GROQ_GPT_OSS_120B),
            Provider.CEREBRAS.model_id(Model.CEREBRAS_ZAI_GLM_4_7),
            Provider.SAMBANOVA.model_id(Model.SAMBANOVA_DEEPSEEK_V3_1),
            Provider.MISTRAL.model_id(Model.MISTRAL_LARGE),
            Provider.CLOUDFLARE.model_id(Model.CLOUDFLARE_GPT_OSS_120B),
            Provider.ANYAPI.model_id(Model.ANYAPI_CLAUDE_SONNET_5),
            Provider.ANYAPI.model_id(Model.ANYAPI_GEMINI_2_5_PRO),
            Provider.OLLAMA.model_id(Model.OLLAMA_QWEN3_CODER_480B_CLOUD),
            Provider.GOOGLE_GENAI.model_id(Model.GEMINI_2_5_PRO),
            # Same flagship-only Alibaba tail as HEAVY, minus the vision entry
            # (escalation never carries an image) — every id here is a strong
            # model that's merely quota-limited, which is what this chain
            # requires (see the ESCALATION note above).
            Provider.ALIBABA.model_id(Model.QWEN3_7_MAX),
            Provider.ALIBABA.model_id(Model.QWEN3_MAX),
            Provider.ALIBABA.model_id(Model.ALIBABA_DEEPSEEK_V4_PRO),
            Provider.ALIBABA.model_id(Model.QWEN3_5_397B_A17B),
            Provider.ALIBABA.model_id(Model.QWQ_PLUS),
            Provider.ALIBABA.model_id(Model.QWEN_MAX),
            Provider.GITHUB.model_id(Model.GPT_4O),
        ],
        ModelChainName.ROUTER: [
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE),
            Provider.GROQ.model_id(Model.GROQ_LLAMA_3_3_70B),
            Provider.HYPERBOLIC.model_id(Model.HYPERBOLIC_LLAMA_3_3_70B),
            Provider.CEREBRAS.model_id(Model.CEREBRAS_GPT_OSS_120B),
            Provider.SAMBANOVA.model_id(Model.SAMBANOVA_LLAMA_3_3_70B),
            Provider.MISTRAL.model_id(Model.MISTRAL_SMALL),
            Provider.CLOUDFLARE.model_id(Model.CLOUDFLARE_LLAMA_3_3_70B),
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI),
            Provider.GITHUB.model_id(Model.GPT_4O_MINI),
            Provider.OLLAMA.model_id(Model.OLLAMA_QWEN3_CODER_480B_CLOUD),
            # Alibaba tail — "flash"-class only: this chain resolves a
            # structured RouterOutput, so it needs models that reliably honor
            # function_calling (the failure mode that disqualified gpt-oss:20b
            # here), not merely the cheapest ids in the catalog.
            Provider.ALIBABA.model_id(Model.QWEN_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_5_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_6_FLASH),
            Provider.ALIBABA.model_id(Model.QWEN3_30B_A3B_INSTRUCT_2507),
            Provider.ALIBABA.model_id(Model.QWEN_TURBO),
        ],
        # Left empty by default: the `_default_to_standard` validator below
        # aliases it to the STANDARD chain when unset, so an uncategorized
        # task lands on the workhorse quality floor and the two never drift
        # out of sync. Set it explicitly to override with a bespoke chain.
        ModelChainName.DEFAULT: [],
    }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider API keys. Only providers with a key set are registered in the gateway.
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    # Native Google AI Studio key (Provider.GOOGLE_GENAI, langchain-google-genai)
    # — talks to Gemini directly instead of through the AnyAPI aggregator.
    # Placed ahead of the ANYAPI_GEMINI_2_5_FLASH/PRO entries in
    # STANDARD/HEAVY/ESCALATION when set (see _default_model_chains); with no
    # key, has_credentials skips it and those chains fall through to AnyAPI's
    # Gemini slugs as before.
    google_api_key: str = ""
    alibaba_api_key: str = ""
    anyapi_api_key: str = ""
    groq_api_key: str = ""
    github_model_key: str = Field(default="", validation_alias="GITHUB_MODEL_KEY")
    hyperbolic_api_key: str = Field(default="", validation_alias="HYPERBOLIC_API_KEY")
    cerebras_api_key: str = Field(default="", validation_alias="CEREBRAS_API_KEY")
    sambanova_api_key: str = Field(default="", validation_alias="SAMBANOVA_API_KEY")
    # Mistral (https://mistral.ai) — native langchain-mistralai integration
    # (Provider.MISTRAL), not an OpenAI-wire remap like the providers above,
    # so it has no base_url field here (see client_factory.build_chat_model).
    mistral_api_key: str = Field(default="", validation_alias="MISTRAL_API_KEY")
    # Cloudflare Workers AI (https://developers.cloudflare.com/workers-ai) —
    # OpenAI-wire remap like SambaNova/Cerebras/etc above (see
    # Provider.CLOUDFLARE and client_factory.build_chat_model), but its
    # base_url embeds the account id, so it's composed in
    # `_default_cloudflare_base_url` below rather than given a fixed default.
    cloudflare_account_id: str = Field(default="", validation_alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_key: str = Field(default="", validation_alias="CLOUDFLARE_API_KEY")

    # Optional override of OpenAI's own endpoint (api.openai.com) — e.g. a
    # corporate proxy in front of it. Leave unset for the default. Not used to
    # reach OpenRouter — that's Provider.OPENROUTER below, its own provider
    # with its own credentials/circuit breaker, since it's a distinct account
    # with its own rate limits/credit balance, not just an alternate endpoint
    # for the same OpenAI account.
    openai_base_url: str = Field(default="", validation_alias="OPENAI_API_URL")

    # OpenRouter (https://openrouter.ai) — a unified OpenAI-wire-format gateway
    # to OpenAI/Anthropic/Google/etc. models behind one key, using OpenRouter's
    # own vendor-slug model ids (openai/gpt-4o, openai/gpt-4o-mini, ...).
    # Separate provider from Provider.OPENAI (own credentials, own circuit
    # breaker) that happens to speak the same wire format — same shape as
    # Provider.ALIBABA/ANYAPI/GROQ — see client_factory.build_chat_model.
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias="OPENROUTER_API_URL",
    )
    openrouter_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")

    # Per-model-id (full "<provider>:<model>" string, not just Model) output
    # ceiling override, applied ahead of MODEL_MAX_COMPLETION_TOKENS in
    # models.py, and — unlike that shared ceiling — enforced even when a
    # caller leaves max_tokens unset (see model_selection.clamp_max_tokens).
    # Exists for cases the shared Model-keyed ceiling can't express: this
    # project's default OpenRouter account's free/low-tier credits can only
    # afford a few thousand output tokens per gpt-4o(-mini) call — far below
    # the model's own 16,384-token published ceiling — so an uncapped request
    # 402s instead of the provider serving a smaller completion. Defaulted
    # here (not just left to .env) so `just eval` and friends work out of the
    # box; override via env if the account backing OPENROUTER_API_KEY
    # changes, e.g. MODEL_MAX_TOKENS_OVERRIDES='{"openrouter:openai/gpt-4o": 16384}'.
    model_max_tokens_overrides: dict[str, int] = Field(
        default_factory=lambda: {
            Provider.OPENROUTER.model_id(Model.GPT_4O_MINI): 3_000,
            Provider.OPENROUTER.model_id(Model.GPT_4O): 3_000,
            Provider.OPENROUTER.model_id(Model.GEMINI_2_5_FLASH_LITE): 3_000,
        }
    )

    # Alibaba DashScope's OpenAI-compatible endpoint (Qwen models). Unlike
    # openai_base_url this is a separate provider (own credentials, own
    # circuit breaker) that happens to speak the same wire format — see
    # Provider.ALIBABA and AIGateway._client.
    alibaba_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        validation_alias="ALIBABA_OPENAI_API_URL",
    )

    # AnyAPI (https://anyapi.ai) — a unified OpenAI-wire-format gateway to
    # 400+ models (OpenAI, Anthropic, Google, ...) behind one key. Separate
    # provider from openai_base_url (own credentials, own circuit breaker),
    # same shape as Provider.ALIBABA — see Provider.ANYAPI and
    # client_factory.build_chat_model.
    anyapi_base_url: str = Field(
        default="https://api.anyapi.ai/v1",
        validation_alias="ANYAPI_API_URL",
    )

    # Groq (https://console.groq.com) — a fast open-weight-model host (Llama,
    # GPT-OSS, ...) that speaks the OpenAI-compatible wire format. Separate
    # provider from openai_base_url (own credentials, own circuit breaker),
    # same shape as Provider.ALIBABA/Provider.ANYAPI — see Provider.GROQ and
    # client_factory.build_chat_model.
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias="GROQ_API_URL",
    )

    # GitHub Models (https://github.com/marketplace/models) — a free-tier,
    # rate-limited catalog of OpenAI/Meta/Microsoft/etc. models, authenticated
    # with a GitHub PAT and speaking the OpenAI-compatible wire format.
    # Separate provider from openai_base_url (own credentials, own circuit
    # breaker), same shape as Provider.ALIBABA/ANYAPI/GROQ — see
    # Provider.GITHUB and client_factory.build_chat_model. Model ids reuse the
    # same "openai/gpt-4o-mini"/"openai/gpt-4o" slugs as Provider.OPENROUTER
    # (GitHub Models' catalog uses the same "publisher/model-name" format).
    github_base_url: str = Field(
        default="https://models.github.ai/inference",
        validation_alias="GITHUB_MODELS_API_URL",
    )

    # Hyperbolic (https://hyperbolic.ai) — a GPU-cloud host serving open-weight
    # models (Llama, DeepSeek, Qwen, ...) at low cost, OpenAI-compatible wire
    # format. Separate provider from openai_base_url (own credentials, own
    # circuit breaker), same shape as Provider.ALIBABA/ANYAPI/GROQ/GITHUB —
    # see Provider.HYPERBOLIC and client_factory.build_chat_model.
    hyperbolic_base_url: str = Field(
        default="https://api.hyperbolic.xyz/v1",
        validation_alias="HYPERBOLIC_API_URL",
    )

    # Cerebras (https://cerebras.ai) — wafer-scale-inference host serving
    # open-weight models (gpt-oss-120b, GLM, Gemma) at very low latency,
    # OpenAI-compatible wire format. Separate provider from openai_base_url
    # (own credentials, own circuit breaker), same shape as
    # Provider.ALIBABA/ANYAPI/GROQ/GITHUB/HYPERBOLIC — see Provider.CEREBRAS
    # and client_factory.build_chat_model. Free-tier keys are tightly
    # rate-limited (5 req/min, 30k tokens/min, verified live) — placed as a
    # mid-chain fallback below, not a primary.
    cerebras_base_url: str = Field(
        default="https://api.cerebras.ai/v1",
        validation_alias="CEREBRAS_API_URL",
    )

    # SambaNova Cloud (https://cloud.sambanova.ai) — wafer-scale RDU-inference
    # host serving open-weight models (DeepSeek-V3.1, Llama-3.3-70B, gpt-oss-
    # 120b), OpenAI-compatible wire format. Separate provider from
    # openai_base_url (own credentials, own circuit breaker), same shape as
    # Provider.ALIBABA/ANYAPI/GROQ/GITHUB/HYPERBOLIC/CEREBRAS — see
    # Provider.SAMBANOVA and client_factory.build_chat_model.
    sambanova_base_url: str = Field(
        default="https://api.sambanova.ai/v1",
        validation_alias="SAMBANOVA_API_URL",
    )

    # Cloudflare Workers AI's OpenAI-compatible endpoint
    # (https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)
    # embeds the account id in the path, unlike every other OpenAI-wire
    # provider's fixed base_url above — left blank here and composed by
    # `_default_to_standard` below from `cloudflare_account_id` when unset, so
    # CLOUDFLARE_API_URL can still override it directly (e.g. a proxy) same as
    # every other *_API_URL field.
    cloudflare_base_url: str = Field(default="", validation_alias="CLOUDFLARE_API_URL")

    # Ollama Cloud (https://ollama.com) — the free/paid hosted last-resort
    # fallback (see Ollama Cloud pricing: a free tier exists, rate-limited).
    # Requires OLLAMA_API_KEY below; client_factory.build_chat_model sends it
    # as an `Authorization: Bearer` header (langchain_ollama/the ollama SDK
    # take no `api_key` constructor kwarg, unlike the other providers here).
    # Overriding OLLAMA_API_URL to point at a self-hosted server instead needs
    # no key at all — see client_factory.has_credentials.
    ollama_base_url: str = Field(default=OLLAMA_CLOUD_BASE_URL, validation_alias="OLLAMA_API_URL")
    ollama_api_key: str = Field(default="", validation_alias="OLLAMA_API_KEY")

    # Base URL of the Ollama server used for RAG *embeddings* (nomic-embed-text),
    # distinct from `ollama_base_url` above (Ollama Cloud, for the chat fallback
    # chains). Points at the local/Docker Ollama that `just up` runs. Only
    # consulted when a `RAG_EMBEDDING_MODEL_CHAIN` entry uses the `ollama:`
    # provider (`ai_gateway.embeddings.build_embeddings_model`); the default
    # in-process HuggingFace path ignores it. Env: OLLAMA_EMBED_BASE_URL.
    ollama_embed_base_url: str = Field(default="http://localhost:11434")

    # Every fallback chain in the gateway, in one place — see
    # `_default_model_chains`'s docstring for the full rationale per chain.
    # Configurable via env, e.g.
    # MODEL_CHAINS='{"heavy": ["openrouter:openai/gpt-4o"]}' overrides just
    # that one chain; unset chains keep their default (`_merge_model_chains`
    # below merges an override in per-key rather than pydantic-settings'
    # normal whole-field replace, which would otherwise silently drop every
    # chain the override didn't mention).
    model_chains: dict[ModelChainName, list[str]] = Field(default_factory=_default_model_chains)

    # Model chain for ai_gateway.embeddings.embed_text — a single
    # Provider.HUGGINGFACE_EMBED entry by default (still a list for consistency
    # with every other chain, and so a fallback could be added later without a
    # code change). Runs in-process via sentence-transformers, so there's no
    # connection config to tune — just install the `huggingface` extra.
    # Configurable via env, e.g.
    # EMBEDDING_MODEL_CHAIN='["huggingface_embed:sentence-transformers/all-MiniLM-L6-v2"]'.
    # Set to an empty list to disable embeddings outright.
    embedding_model_chain: list[str] = Field(
        default_factory=lambda: [Provider.HUGGINGFACE_EMBED.model_id(Model.MINILM_L6_V2)]
    )

    # How many cross-encoder rerank passes may run at once
    # (`ai_gateway.reranking.rerank_scores`). The pass is CPU-bound and torch
    # already parallelizes one `predict` across cores, so unbounded concurrent
    # reranks oversubscribe the box and every request gets slower than if they
    # had queued. Bounded low on CPU; raise it on a GPU host, where a single
    # pass leaves the device underutilized. Env: RERANK_MAX_CONCURRENCY.
    rerank_max_concurrency: int = 2

    # Max token sequence length the cross-encoder tokenizes each
    # `(query, candidate)` pair to. Cross-encoder cost scales ~quadratically
    # with sequence length, and a reranker like bge-reranker-v2-m3 defaults to
    # a very long context (thousands of tokens) — so an uncapped pass over a
    # chunk with a long `context_header + text` is far more expensive than the
    # relevance signal needs. 512 is the standard reranking window and the
    # dominant lever on rerank latency; raise only if candidates are genuinely
    # longer and the extra tokens carry signal. Env: RERANKER_MAX_LENGTH.
    reranker_max_length: int = 512

    # Optional remote reranker — the base URL of a HuggingFace TEI server
    # exposing /rerank (run natively via `just tei-up`, or as a GPU container in
    # production). When set, `ai_gateway.reranking.rerank_scores` scores pairs
    # over HTTP instead of loading the in-process CrossEncoder; unset (default) =
    # in-process. On any HTTP failure it degrades to the local pass, then to
    # unreranked — the never-raise contract holds across both hops, so this is a
    # latency lever, not a hard dependency. Env: RERANKER_ENDPOINT.
    reranker_endpoint: str | None = None

    # Per-request wall-clock cap for a remote rerank call (seconds). Larger than
    # a single embed: a rerank scores a whole candidate list in one request.
    # Env: RERANK_REQUEST_TIMEOUT_SECONDS.
    rerank_request_timeout_seconds: float = 60.0

    # Circuit breaker tuning (per model). circuit_recovery_seconds is how
    # long an OPEN circuit stays open before a probe (HALF_OPEN) is allowed
    # — defaults to 30 minutes; override via env e.g. CIRCUIT_RECOVERY_SECONDS=60.
    # The CLOSED -> OPEN trigger is a rolling failure *rate* over the last
    # circuit_window_size calls (also bounded to circuit_window_seconds), not
    # a consecutive-failure count — a rate-limited provider that intermittently
    # succeeds never accumulates a streak, so a counter would leave it in every
    # fallback chain forever. min_window_calls keeps one unlucky failure on a
    # rarely-used model from tripping it on a 1/1 sample.
    circuit_failure_rate_threshold: float = 0.5
    circuit_min_window_calls: int = 4
    circuit_window_size: int = 20
    circuit_window_seconds: float = 300.0
    circuit_recovery_seconds: float = 1800.0
    circuit_half_open_max_calls: int = 1

    # Retry tuning for transient errors within a single provider attempt.
    llm_max_retries: int = 2
    llm_retry_base_seconds: float = 0.5

    # Per-attempt wall-clock cap handed to the provider client. Without one,
    # a hung provider holds the whole fallback chain open indefinitely — the
    # circuit breaker can't help, since it only ever sees an attempt that
    # finished. A timeout surfaces as a transient error, so the chain moves
    # on and the breaker gets its signal. Generous enough not to truncate a
    # slow-but-working long generation; set to 0 to disable.
    llm_request_timeout_seconds: float = 60.0

    # Root log level across the gateway/flows/API layers (e.g. DEBUG, INFO,
    # WARNING). Noisy third-party loggers (httpcore, watchfiles, ...) are
    # always capped at WARNING regardless of this setting.
    log_level: str = "INFO"

    # logs/app.log rotation: rotate once it hits log_max_bytes, keep up to
    # log_backup_count rotated files (app.log.1, .2, ...) before deleting the
    # oldest, so disk usage stays bounded without external logrotate setup.
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 5

    @model_validator(mode="before")
    @classmethod
    def _merge_model_chains(cls, data: object) -> object:
        """pydantic-settings replaces a dict field wholesale on override
        (env var, .env, or an init kwarg) rather than merging it key-by-key
        with the default — so `MODEL_CHAINS='{"heavy": [...]}'` would
        otherwise silently drop light/standard/escalation/router/default
        instead of overriding just "heavy". Merge any provided override on
        top of `_default_model_chains()` here instead, so each chain can
        still be overridden independently, matching the pre-consolidation
        behavior where each chain was its own field/env var. Keys are
        normalized to `ModelChainName.value` so a plain JSON string key (env)
        and a `ModelChainName` member (direct construction, e.g. in tests)
        merge the same way; an unrecognized key raises immediately (a typo
        here should fail loudly, not be silently ignored — a stale chain-name
        env var previously went unnoticed for a while under the old
        per-chain-field design, see the MODEL_CHAINS comment in
        .github/workflows/ci.yml)."""
        if not isinstance(data, dict):
            return data
        override = data.get("model_chains")
        if not override:
            return data
        merged = {name.value: chain for name, chain in _default_model_chains().items()}
        merged.update({ModelChainName(key).value: chain for key, chain in override.items()})
        return {**data, "model_chains": merged}

    @model_validator(mode="after")
    def _default_to_standard(self) -> "Settings":
        # An unset DEFAULT chain aliases to STANDARD rather than carrying a
        # duplicate list — so the uncategorized-task fallback tracks the
        # workhorse tier's floor automatically instead of drifting from it.
        if not self.model_chains.get(ModelChainName.DEFAULT):
            self.model_chains[ModelChainName.DEFAULT] = self.model_chains[ModelChainName.STANDARD]
        # Cloudflare's base_url embeds the account id, so compose it here
        # (once both fields are loaded) rather than a fixed Field default —
        # only when CLOUDFLARE_API_URL wasn't set explicitly and an account
        # id is actually available to compose it from.
        if not self.cloudflare_base_url and self.cloudflare_account_id:
            self.cloudflare_base_url = (
                f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}/ai/v1"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def known_model_ids() -> list[str]:
    """Every `"provider:model"` id this app's fallback chains actually use —
    the source for `GET /admin/evals/models` (`api.admin`), whose
    dropdown lets an admin pick a model to run an eval suite against. Built
    by flattening `Settings.model_chains` rather than a `Model`×`Provider`
    cross-product: not every model is valid on every provider (e.g.
    `Model.GEMINI_2_5_FLASH` only ever pairs with `Provider.GOOGLE_GENAI` or
    its own `ANYAPI_GEMINI_2_5_FLASH` alias), so a cross-product would offer
    invalid selections. `evals`/`api` call this rather than importing `Model`/
    `Provider` itself (`.claude/rules/architecture.md` — feature layers pass
    a `"provider:model"` string through, never a hardcoded model name)."""
    ids = {model_id for chain in get_settings().model_chains.values() for model_id in chain}
    return sorted(ids)
