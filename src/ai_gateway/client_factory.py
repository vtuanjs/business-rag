"""Builds LangChain chat model clients for a "<provider>:<model>" id.

Isolates provider-SDK wiring — which settings field holds a provider's API
key, provider-specific `base_url` quirks, extended-thinking kwargs — so
`AIGateway` only ever deals with already-configured `BaseChatModel`
instances, never provider kwargs directly.
"""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from ai_gateway.providers import Provider
from ai_gateway.settings import OLLAMA_CLOUD_BASE_URL, Settings
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS, thinking_kwargs
from pkg.utils import parse_model_id

PROVIDER_KEY_FIELDS = {
    Provider.OPENAI: "openai_api_key",
    Provider.OPENROUTER: "openrouter_api_key",
    Provider.ANTHROPIC: "anthropic_api_key",
    Provider.GOOGLE_GENAI: "google_api_key",
    Provider.ALIBABA: "alibaba_api_key",
    Provider.ANYAPI: "anyapi_api_key",
    Provider.GROQ: "groq_api_key",
    Provider.OLLAMA: "ollama_api_key",
    Provider.GITHUB: "github_model_key",
    Provider.HYPERBOLIC: "hyperbolic_api_key",
    Provider.CEREBRAS: "cerebras_api_key",
    Provider.SAMBANOVA: "sambanova_api_key",
    Provider.MISTRAL: "mistral_api_key",
    Provider.CLOUDFLARE: "cloudflare_api_key",
}

# Providers that speak the OpenAI wire format with no native LangChain
# integration: ride the "openai" integration pointed at their own base_url
# (plus their own key, via PROVIDER_KEY_FIELDS above).
OPENAI_WIRE_BASE_URL_FIELDS = {
    Provider.OPENROUTER: "openrouter_base_url",
    Provider.ALIBABA: "alibaba_base_url",
    Provider.ANYAPI: "anyapi_base_url",
    Provider.GROQ: "groq_base_url",
    Provider.GITHUB: "github_base_url",
    Provider.HYPERBOLIC: "hyperbolic_base_url",
    Provider.CEREBRAS: "cerebras_base_url",
    Provider.SAMBANOVA: "sambanova_base_url",
    Provider.CLOUDFLARE: "cloudflare_base_url",
}


def parse_provider(provider: str) -> Provider | None:
    """`Provider(provider)`, or None for a provider not in the enum (assume
    the SDK picks up credentials/behavior from env, same as an unrecognized
    `Model` is assumed tool-capable elsewhere)."""
    try:
        return Provider(provider)
    except ValueError:
        return None


def has_credentials(settings: Settings, provider: str) -> bool:
    provider_enum = parse_provider(provider)
    if provider_enum is None:
        return True
    if provider_enum == Provider.OLLAMA:
        # Ollama Cloud needs OLLAMA_API_KEY; pointed anywhere else (a
        # self-hosted/local server) needs no auth at all.
        return bool(settings.ollama_api_key) or settings.ollama_base_url != OLLAMA_CLOUD_BASE_URL
    if provider_enum == Provider.CLOUDFLARE:
        # Cloudflare's base_url embeds the account id (Settings composes it
        # from CLOUDFLARE_ACCOUNT_ID) — a key with no account id can't reach
        # any endpoint, so require both rather than just the key.
        return bool(settings.cloudflare_api_key) and bool(settings.cloudflare_base_url)
    key_field = PROVIDER_KEY_FIELDS.get(provider_enum)
    if key_field is None:
        return True
    return bool(getattr(settings, key_field))


def ollama_connection_kwargs_for(base_url: str, api_key: str) -> dict[str, Any]:
    """`base_url`/auth kwargs for any `langchain-ollama` client (`ChatOllama`
    or `OllamaEmbeddings`) — the underlying `ollama` SDK takes no `api_key`
    constructor kwarg; auth is a bearer token header instead, passed through
    `client_kwargs` to its httpx client."""
    kwargs: dict[str, Any] = {}
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["client_kwargs"] = {"headers": {"Authorization": f"Bearer {api_key}"}}
    return kwargs


def ollama_connection_kwargs(settings: Settings) -> dict[str, Any]:
    """`Provider.OLLAMA` (chat)'s connection — see
    `ollama_connection_kwargs_for`. Embeddings are unrelated: they run
    in-process via `Provider.HUGGINGFACE_EMBED`
    (`ai_gateway.embeddings.build_embeddings_model`), with no Ollama server
    involved at all."""
    return ollama_connection_kwargs_for(settings.ollama_base_url, settings.ollama_api_key)


def build_chat_model(
    settings: Settings,
    model_id: str,
    temperature: float,
    *,
    thinking: bool = False,
    thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS,
    max_tokens: int | None = None,
) -> BaseChatModel:
    provider, model = parse_model_id(model_id)
    provider_enum = parse_provider(provider)
    kwargs: dict[str, Any] = {"model_provider": provider, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    # AIGateway._invoke_with_retry is the single owner of retry/backoff
    # (ADR-scoped to the gateway layer). Every LangChain integration except
    # `langchain-ollama` (no `max_retries` field) defaults to its own
    # internal retry-on-transient-error loop, which would otherwise retry
    # silently underneath the gateway's retry/circuit-breaker — doubling
    # backoff delay and hiding failures from the breaker until both layers
    # give up.
    if provider_enum != Provider.OLLAMA:
        kwargs["max_retries"] = 0
    # Bounds a single attempt so a hung provider can't hold the fallback
    # chain open — see `Settings.llm_request_timeout_seconds`. `langchain-ollama`
    # names this field `timeout`; every other integration takes `request_timeout`.
    if settings.llm_request_timeout_seconds > 0:
        timeout_field = "timeout" if provider_enum == Provider.OLLAMA else "request_timeout"
        kwargs[timeout_field] = settings.llm_request_timeout_seconds
    key_field = PROVIDER_KEY_FIELDS.get(provider_enum) if provider_enum else None
    if key_field and getattr(settings, key_field) and provider_enum != Provider.OLLAMA:
        kwargs["api_key"] = getattr(settings, key_field)
    if provider_enum == Provider.OLLAMA:
        kwargs.update(ollama_connection_kwargs(settings))
    if provider_enum == Provider.OPENAI and settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    elif base_url_field := OPENAI_WIRE_BASE_URL_FIELDS.get(provider_enum):
        kwargs["model_provider"] = "openai"
        kwargs["base_url"] = getattr(settings, base_url_field)
    if thinking:
        kwargs.update(thinking_kwargs(provider_enum, thinking_budget_tokens))
    return init_chat_model(model, **kwargs)


def structured_output_method(provider_enum: Provider | None) -> str | None:
    """Per-provider override for `with_structured_output`'s `method` kwarg.

    `None` leaves each integration's own default in place (e.g. `langchain-ollama`
    defaults to `"json_schema"`, which binds Ollama's `format=<json schema>` param
    for constrained decoding). Ollama Cloud's larger cloud-hosted models (e.g.
    `gpt-oss:*-cloud`) don't reliably honor that constraint — they return
    free-form prose that fails `JsonOutputParser`. `"function_calling"` routes
    through tool-calling instead, which these models follow far more reliably.
    Groq rides `langchain-openai`, whose default `"json_schema"` method sends
    `response_format={"type": "json_schema", ...}` — not every model in Groq's
    catalog (e.g. `llama-3.1-8b-instant`) supports that response format, and the
    request is rejected outright (400) rather than degrading gracefully.
    `"function_calling"` is broadly supported across Groq's catalog instead.
    Alibaba (DashScope's OpenAI-wire endpoint) also rides `langchain-openai`,
    but rejects `response_format` of type `json_object`/`json_schema` unless the
    literal word "json" appears in the messages (a DashScope-side constraint we
    don't control from the gateway) — again a hard 400. `"function_calling"`
    sidesteps `response_format` entirely, so it works without polluting prompts.
    Cerebras (also OpenAI-wire) rejects any array-typed schema field carrying
    `minItems`/`maxItems` (e.g. a Pydantic `list[str] = Field(min_length=...,
    max_length=...)`, as in `HintOutput.hints`) with the same hard 400 on
    `response_format` — `"function_calling"` avoids emitting `response_format`
    at all, so those constraints never reach Cerebras' schema validator.
    """
    if provider_enum in (
        Provider.OLLAMA,
        Provider.GROQ,
        Provider.ALIBABA,
        Provider.CEREBRAS,
    ):
        return "function_calling"
    return None
