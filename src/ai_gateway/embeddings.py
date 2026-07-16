"""Text embeddings — a narrower capability than `AIGateway.chat`, kept as
its own small module rather than a method on `AIGateway`: embedding calls
are a different shape (`aembed_query`, not `ainvoke`) and, for the one
caller today (the escalation tool domain's semantic-reuse check, a
best-effort dedup side-channel), don't warrant the full
circuit-breaker/retry/tracing machinery `AIGateway.chat` provides. `Provider
SDKs imported ONLY inside ai_gateway` still applies — `embed_text` is the
only place outside `client_factory`/`gateway` that touches a LangChain
client directly.

`embed_text` never raises: every caller treats a missing embedding as "skip
the optional reuse check," not a hard failure.
"""

import logging

from langchain_core.embeddings import Embeddings

from ai_gateway.client_factory import parse_provider
from ai_gateway.providers import Provider
from ai_gateway.settings import Settings, get_settings
from pkg.utils import parse_model_id

logger = logging.getLogger(__name__)

# Built `Embeddings` clients keyed by full `"<provider>:<model>"` id. The model
# is fully determined by that id (`settings` doesn't affect construction), and
# building one loads the sentence-transformers weights *and* probes the
# HuggingFace Hub for the model's optional config files — a fixed set of which
# this model lacks, so each construction emits a burst of harmless 404s over the
# network. `embed_text` runs once per exemplar, so without this cache a single
# `sync-tools`/eval pass reloaded the model (and re-ran that Hub probing) dozens
# of times. Cache the instance so it loads exactly once per process.
_MODEL_CACHE: dict[str, Embeddings] = {}

# nomic-ai/nomic-embed-text-v1.5 is an asymmetric embedding model: it was
# trained with a task-instruction prefix on the input text ("search_document: "
# for indexed content, "search_query: " for a search query) and retrieval
# quality degrades without it. Its published sentence-transformers config
# doesn't populate `prompts` with that prefix text (the built-in `prompt_name=`
# encode kwarg resolves to an empty string), so the prefix is prepended to the
# raw text here instead. It also requires `trust_remote_code` to load its
# custom modeling file. Every other model this gateway loads (MiniLM, bge-m3)
# is symmetric and needs neither — this stays a single special case rather
# than a per-model config table since it's the only asymmetric model in use.
_NOMIC_EMBED_TEXT_V1_5 = "nomic-ai/nomic-embed-text-v1.5"
_NOMIC_QUERY_PREFIX = "search_query: "
_NOMIC_DOCUMENT_PREFIX = "search_document: "


def build_embeddings_model(settings: Settings, model_id: str) -> Embeddings:
    """Build (or return a cached) `Embeddings` client for a
    `"<provider>:<model>"` id. Only `Provider.HUGGINGFACE_EMBED` is supported
    today (the only provider configured in `Settings.embedding_model_chain`'s
    default) — raises `ValueError` for anything else, same fail-fast spirit as
    `pkg.utils.parse_model_id` on a malformed id, since silently misrouting an
    embedding call is worse than erroring loudly to the (internal,
    best-effort) caller.

    The built client is memoized in `_MODEL_CACHE` keyed by `model_id`: loading
    the weights and probing the HuggingFace Hub is expensive and identical for a
    given id, so it must happen once per process, not once per `embed_text`
    call (which is once per exemplar during a catalog sync).

    `langchain_huggingface`/`sentence-transformers` are an optional extra
    (`uv sync --extra huggingface`), so the import is deferred to here rather
    than at module top: an install without the extra keeps `ai_gateway`
    importable, and the resulting `ImportError` is caught by `embed_text` like
    any other failure — degrading to "no embedding available" rather than
    breaking. Constructing the client loads (and, on first use, downloads) the
    model weights, so it runs in-process with no external server or API key.
    """
    provider, model = parse_model_id(model_id)
    provider_enum = parse_provider(provider)
    if provider_enum != Provider.HUGGINGFACE_EMBED:
        raise ValueError(f"Unsupported embedding provider {provider!r} in {model_id!r}")
    cached = _MODEL_CACHE.get(model_id)
    if cached is not None:
        return cached
    from langchain_huggingface import HuggingFaceEmbeddings

    model_kwargs = {"trust_remote_code": True} if model == _NOMIC_EMBED_TEXT_V1_5 else {}
    client = HuggingFaceEmbeddings(model_name=model, model_kwargs=model_kwargs)
    _MODEL_CACHE[model_id] = client
    return client


async def embed_text(
    text: str, model_chain: list[str] | None = None, *, is_query: bool = True
) -> list[float] | None:
    """Embed `text` with the first working model in `model_chain` (default:
    `Settings.embedding_model_chain`). Returns `None` — never raises — if
    every model in the chain fails, so callers degrade to "no embedding
    available" rather than breaking on a missing/misconfigured provider.

    `is_query` distinguishes a search query from indexed content (a document
    chunk/figure caption) — only matters for an asymmetric model like
    `_NOMIC_EMBED_TEXT_V1_5`, which needs a different prefix for each; ignored
    by every other (symmetric) model. Defaults to `True` since most callers
    (tool routing, semantic cache) embed an ad hoc lookup string, not corpus
    content."""
    settings = get_settings()
    chain = model_chain if model_chain is not None else settings.embedding_model_chain
    for model_id in chain:
        try:
            provider, model = parse_model_id(model_id)
            client = build_embeddings_model(settings, model_id)
            if model == _NOMIC_EMBED_TEXT_V1_5:
                prefix = _NOMIC_QUERY_PREFIX if is_query else _NOMIC_DOCUMENT_PREFIX
                text = f"{prefix}{text}"
            return await client.aembed_query(text)
        except Exception as exc:  # noqa: BLE001 — best-effort, caller just skips reuse
            logger.warning("embed_text: model %s failed: %s", model_id, exc)
    return None


async def prewarm_embeddings(model_chain: list[str] | None = None) -> bool:
    """Load and cache the embedding model ahead of the first request, by
    running one throwaway `embed_text` — which both constructs the model
    (populating `_MODEL_CACHE`) and exercises a real embed, so no request pays
    that one-time cost mid-flight. Meant to be called once from the app's
    startup/lifespan; returns whether an embedding is available (a `None` result
    means the `huggingface` extra isn't installed or the chain is empty — the
    same best-effort degrade as `embed_text`, never an error that blocks
    startup). Returns `True` if the model loaded, `False` otherwise."""
    return await embed_text("warmup", model_chain=model_chain) is not None
