"""Static USD-per-million-token price list, keyed by `Model`.

Indicative list prices for computing an approximate cost per request in
traces — not wired to any billing system, and not auto-updated when a
provider changes its pricing. Local Ollama models cost (0, 0). A model with
no entry here (or missing token counts) prices as `None` rather than
guessing, so a trace never shows a fabricated cost for a model it doesn't
recognize.
"""

from ai_gateway.models import Model, model_enum_or_none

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
}


def estimate_cost_usd(
    model_id: str, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    """Cost of one call, or None if the model is unpriced or token counts
    are unknown (schema/tool calls whose provider didn't return usage)."""
    if input_tokens is None or output_tokens is None:
        return None
    model_enum = model_enum_or_none(model_id)
    if model_enum is None:
        return None
    prices = MODEL_PRICING_USD_PER_MILLION.get(model_enum)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
