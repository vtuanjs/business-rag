"""Provider-specific kwargs for opting a call into extended/deliberate reasoning."""

from typing import Any

from ai_gateway.providers import Provider

DEFAULT_THINKING_BUDGET_TOKENS = 2048


def thinking_kwargs(provider_enum: Provider | None, budget_tokens: int) -> dict[str, Any]:
    """Provider-specific extra kwargs to enable extended/deliberate reasoning.

    Param names match each provider's documented extended-thinking API; if a
    provider's SDK version changes its shape, update here only — call sites
    stay on the generic `thinking=` toggle. Providers with no known
    extended-thinking mode (OpenAI's gpt-4o family, Ollama) get no extra
    kwargs — `thinking=True` is then a silent no-op for that model, same as
    an unrecognized `model_chain` entry falls through untouched elsewhere.
    """
    if provider_enum == Provider.ANTHROPIC:
        # The Anthropic API rejects any temperature other than 1 while
        # thinking is enabled, so this overrides whatever was requested.
        return {
            "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
            "temperature": 1,
        }
    if provider_enum == Provider.GOOGLE_GENAI:
        return {"thinking_budget": budget_tokens}
    return {}
