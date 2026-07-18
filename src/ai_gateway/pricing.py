"""Static USD-per-million-token price list, keyed by `Model`.

Indicative list prices for computing an approximate cost per request in
traces — not wired to any billing system, and not auto-updated when a
provider changes its pricing. Local Ollama models cost (0, 0). A model with
no entry here (or missing token counts) prices as `None` rather than
guessing, so a trace never shows a fabricated cost for a model it doesn't
recognize.
"""

from ai_gateway.models import Model, model_enum_or_none
from ai_gateway.registry import get_finetuned_model

# (input $ / 1M tokens, output $ / 1M tokens)
MODEL_PRICING_USD_PER_MILLION: dict[Model, tuple[float, float]] = {
    Model.GPT_4O_MINI: (0.15, 0.60),
    Model.GPT_4O: (2.50, 10.00),
    Model.CLAUDE_HAIKU_4_5: (0.80, 4.00),
    Model.CLAUDE_SONNET_4_5: (3.00, 15.00),
    Model.GEMINI_2_5_FLASH: (0.30, 2.50),
    Model.GEMINI_2_5_PRO: (1.25, 10.00),
    Model.GEMINI_2_5_FLASH_LITE: (0.10, 0.40),
    Model.QWEN_TURBO: (0.05, 0.20),
    Model.QWEN_PLUS: (0.40, 1.20),
    Model.QWEN_MAX: (1.60, 6.40),
    Model.QWEN3_4B: (0.0, 0.0),
    # Ollama Cloud (Provider.OLLAMA) — these are the keyless, OLLAMA_API_KEY-
    # only free-tier fallback models (ADR 0001); Ollama Cloud doesn't bill
    # per-token on the free tier, so priced free like this repo's other
    # free-tier entries (e.g. ANYAPI_GEMMA_4_26B_FREE) rather than guessing at
    # a rate that was never charged.
    Model.OLLAMA_GPT_OSS_20B_CLOUD: (0.0, 0.0),
    Model.OLLAMA_GPT_OSS_120B_CLOUD: (0.0, 0.0),
    Model.OLLAMA_QWEN3_CODER_480B_CLOUD: (0.0, 0.0),
    # AnyAPI doesn't publish per-model pricing via its API; approximated from
    # the underlying provider's own list price for the same model.
    Model.ANYAPI_CLAUDE_HAIKU_4_5: (0.80, 4.00),
    Model.ANYAPI_CLAUDE_SONNET_5: (3.00, 15.00),
    Model.ANYAPI_GEMINI_2_5_FLASH: (0.30, 2.50),
    Model.ANYAPI_GEMINI_2_5_PRO: (1.25, 10.00),
    Model.ANYAPI_GEMMA_4_26B_FREE: (0.0, 0.0),
    Model.GROQ_LLAMA_3_1_8B: (0.05, 0.08),
    Model.GROQ_LLAMA_3_3_70B: (0.59, 0.79),
    Model.GROQ_GPT_OSS_120B: (0.15, 0.75),
    Model.HYPERBOLIC_LLAMA_3_1_8B: (0.10, 0.10),
    Model.HYPERBOLIC_LLAMA_3_3_70B: (0.40, 0.40),
    Model.HYPERBOLIC_DEEPSEEK_V3: (0.25, 1.00),
    # Cerebras doesn't publish a per-model token-pricing table (Developer tier
    # is pay-per-token, but rates aren't in its API/docs) — gpt-oss-120b
    # approximated from Groq's published price for the identical open-weight
    # model (GROQ_GPT_OSS_120B); the two preview-only models (zai-glm-4.7,
    # gemma-4-31b) aren't billed separately yet, so priced free like this
    # repo's other preview/free-tier entries (e.g. ANYAPI_GEMMA_4_26B_FREE)
    # until Cerebras publishes standalone rates.
    Model.CEREBRAS_GPT_OSS_120B: (0.15, 0.75),
    Model.CEREBRAS_ZAI_GLM_4_7: (0.0, 0.0),
    Model.CEREBRAS_GEMMA_4_31B: (0.0, 0.0),
    # SambaNova's pricing page wasn't reachable while adding this provider —
    # approximated from the identical open-weight model's published price
    # elsewhere in this chain (DeepSeek-V3 via Hyperbolic, Llama-3.3-70B via
    # Groq) rather than guessing a SambaNova-specific rate.
    Model.SAMBANOVA_DEEPSEEK_V3_1: (0.25, 1.00),
    Model.SAMBANOVA_LLAMA_3_3_70B: (0.59, 0.79),
    # Mistral's own published API pricing (https://mistral.ai/pricing).
    Model.MISTRAL_LARGE: (2.00, 6.00),
    Model.MISTRAL_SMALL: (0.10, 0.30),
    # Cloudflare Workers AI's own published per-model USD/M-token rates
    # (https://developers.cloudflare.com/workers-ai/platform/pricing/) — the
    # page bills primarily in Neurons, but publishes a token-rate table for
    # comparison, which these entries use directly.
    Model.CLOUDFLARE_LLAMA_3_3_70B: (0.293, 2.253),
    Model.CLOUDFLARE_GPT_OSS_120B: (0.35, 0.75),
    # Alibaba Model Studio's wide Qwen catalog. Model Studio doesn't publish
    # one machine-readable per-model rate table, so these are approximated
    # from another host's published list price for the same model — the same
    # approach already taken for the ANYAPI_*/SAMBANOVA_*/CEREBRAS_GPT_OSS_120B
    # entries above. Two consequences worth knowing when reading a trace:
    # these are indicative, not Model Studio's billed rate, and they're
    # non-zero even though the first 1M tokens per model are free under the
    # new-account quota (see Model.QWEN3_7_MAX's comment) — so a trace
    # overstates cost until that quota is spent. Priced anyway rather than
    # zeroed, since the quota expires 90 days after activation and a silently
    # free-priced chain would then under-report every call.
    Model.QWEN_FLASH: (0.05, 0.20),
    Model.QWEN3_7_MAX: (1.475, 4.425),
    Model.QWEN3_7_PLUS: (0.32, 1.28),
    Model.QWEN3_6_PLUS: (0.325, 1.95),
    Model.QWEN3_6_FLASH: (0.188, 1.125),
    Model.QWEN3_6_27B: (0.45, 2.70),
    Model.QWEN3_6_35B_A3B: (0.14, 1.00),
    Model.QWEN3_5_PLUS: (0.30, 1.80),
    Model.QWEN3_5_FLASH: (0.065, 0.26),
    Model.QWEN3_5_27B: (0.26, 2.60),
    Model.QWEN3_5_35B_A3B: (0.14, 1.00),
    Model.QWEN3_5_397B_A17B: (0.39, 2.34),
    Model.QWEN3_5_122B_A10B: (0.26, 2.08),
    Model.QWEN3_MAX: (0.78, 3.90),
    Model.QWEN3_MAX_PREVIEW: (0.78, 3.90),
    Model.QWEN3_7_MAX_PREVIEW: (1.475, 4.425),
    Model.QWEN3_6_MAX_PREVIEW: (1.04, 6.24),
    Model.QWEN3_235B_A22B: (0.455, 1.82),
    Model.QWEN3_235B_A22B_INSTRUCT_2507: (0.09, 0.55),
    Model.QWEN3_235B_A22B_THINKING_2507: (0.15, 1.495),
    Model.QWEN3_30B_A3B: (0.13, 0.52),
    Model.QWEN3_30B_A3B_INSTRUCT_2507: (0.10, 0.30),
    Model.QWEN3_30B_A3B_THINKING_2507: (0.13, 1.56),
    Model.QWEN3_NEXT_80B_INSTRUCT: (0.10, 1.10),
    Model.QWEN3_NEXT_80B_THINKING: (0.098, 0.78),
    Model.QWEN3_32B: (0.08, 0.28),
    Model.QWEN3_14B: (0.227, 0.91),
    Model.QWEN3_8B: (0.117, 0.455),
    # qwq-plus isn't listed by the reference host; approximated from the
    # same-generation qwen3-max entries above rather than left unpriced.
    Model.QWQ_PLUS: (0.78, 3.90),
    Model.ALIBABA_DEEPSEEK_V3_2: (0.269, 0.40),
    Model.ALIBABA_DEEPSEEK_V4_FLASH: (0.098, 0.196),
    Model.ALIBABA_DEEPSEEK_V4_PRO: (0.435, 0.87),
    # qwen3-vl-plus/flash, the qwen-vl-* generation, and qvq-max aren't listed
    # by the reference host; approximated from their nearest listed sibling
    # (qwen3-vl-235b-a22b-instruct / qwen3-vl-30b-a3b-instruct).
    Model.QWEN3_VL_PLUS: (0.21, 1.90),
    Model.QWEN3_VL_FLASH: (0.13, 0.52),
    Model.QWEN3_VL_235B_A22B_INSTRUCT: (0.21, 1.90),
    Model.QWEN3_VL_235B_A22B_THINKING: (0.26, 2.60),
    Model.QWEN_VL_PLUS: (0.21, 1.90),
    Model.QWEN_VL_MAX: (0.80, 1.00),
    Model.QVQ_MAX: (0.80, 1.00),
    Model.QWEN3_CODER_PLUS: (0.65, 3.25),
    Model.QWEN3_CODER_FLASH: (0.195, 0.975),
    Model.QWEN3_CODER_NEXT: (0.11, 0.80),
    Model.QWEN3_CODER_480B_A35B_INSTRUCT: (0.30, 1.00),
}


def price_per_million(model_id: str) -> tuple[float, float] | None:
    """`(input $/1M, output $/1M)` for a model id, consulting both the static
    table and the runtime fine-tuned registry — or None if unknown. Lets a
    caller (e.g. `finetune`, deriving a fine-tuned model's price from its base)
    read a price without importing the `Model` enum, keeping model *names*
    inside this package per the routing-is-config rule."""
    model_enum = model_enum_or_none(model_id)
    if model_enum is not None:
        return MODEL_PRICING_USD_PER_MILLION.get(model_enum)
    finetuned = get_finetuned_model(model_id)
    if finetuned is None:
        return None
    return (finetuned.input_price_per_million, finetuned.output_price_per_million)


def estimate_cost_usd(
    model_id: str, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    """Cost of one call, or None if the model is unpriced or token counts
    are unknown (schema/tool calls whose provider didn't return usage)."""
    if input_tokens is None or output_tokens is None:
        return None
    model_enum = model_enum_or_none(model_id)
    if model_enum is None:
        # Not a statically-known model — it may be a fine-tuned model
        # registered at runtime (`ai_gateway.registry`), which carries its own
        # price so its traces show a real cost like any other model.
        finetuned = get_finetuned_model(model_id)
        if finetuned is None:
            return None
        input_price, output_price = (
            finetuned.input_price_per_million,
            finetuned.output_price_per_million,
        )
        return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
    prices = MODEL_PRICING_USD_PER_MILLION.get(model_enum)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
