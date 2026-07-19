"""Text embeddings — a narrower capability than `AIGateway.chat`, kept as
its own small module rather than a method on `AIGateway`: embedding calls
are a different shape (`aembed_query`, not `ainvoke`) and don't warrant the
full circuit-breaker/retry/tracing machinery `AIGateway.chat` provides.
`Provider SDKs imported ONLY inside ai_gateway` still applies — `embed_text`
is the only place outside `client_factory`/`gateway` that touches a
LangChain client directly.

`embed_text` never raises: a retrieval channel or tool-routing layer treats
a missing embedding as "degrade to no ranking," not a hard failure. The one
exception is ingestion, which re-raises rather than persist a null vector
(see `ingestion.sync`).
"""

import asyncio
import logging
import threading

from langchain_core.embeddings import Embeddings
from opentelemetry import trace as otel_trace

from ai_gateway.client_factory import parse_provider
from ai_gateway.providers import Provider
from ai_gateway.settings import Settings, get_settings
from ai_gateway.tracing import _EMBEDDING_FAILURE_KIND, SPAN_KIND_ATTR
from pkg.utils import parse_model_id, redact_pii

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

# One lock per cached model, plus a lock guarding the two dicts themselves.
#
# The cached client wraps a single in-process sentence-transformers model, and a
# forward pass through it is NOT thread-safe: nomic-embed-text-v1.5's
# `trust_remote_code` modeling caches rotary position embeddings on the module,
# keyed by sequence length, so two concurrent `embed_query` calls with
# different-length inputs corrupt each other's cache and one dies with "The size
# of tensor a (N) must match the size of tensor b (M)". That matters here
# because callers embed concurrently by design — `retrieval.pipeline` gathers
# dense + graph + one dense per expansion query in a single `asyncio.gather`,
# and `evals.retrieval` runs cases under a semaphore — and because `embed_text`
# swallows the failure, the symptom is a silently empty retrieval channel
# rather than an error.
#
# `threading.Lock` (not `asyncio.Lock`): the forward pass runs in a thread-pool
# worker, and there can be several event loops in one process (the API's, plus
# a background worker's), so mutual exclusion has to be at
# the thread level. It's acquired *inside* the worker thread (see `embed_text`),
# so a waiting caller never blocks its event loop. Serializing costs little:
# these are CPU-bound calls on one shared model that already contended, and a
# correct serial embed beats a racing empty one.
_MODEL_LOCKS: dict[str, threading.Lock] = {}
_CACHE_GUARD = threading.Lock()

# nomic-ai/nomic-embed-text-v1.5 is an asymmetric embedding model: it was
# trained with a task-instruction prefix on the input text ("search_document: "
# for indexed content, "search_query: " for a search query) and retrieval
# quality degrades without it. Its published sentence-transformers config
# doesn't populate `prompts` with that prefix text (the built-in `prompt_name=`
# encode kwarg resolves to an empty string), and the Ollama packaging doesn't
# add it either, so the prefix is prepended to the raw text here instead. The HF
# packaging also requires `trust_remote_code` to load its custom modeling file.
# Every other model this gateway loads (MiniLM, bge-m3) is symmetric and needs
# neither — this stays a single special case rather than a per-model config
# table since it's the only asymmetric model in use.
_NOMIC_EMBED_TEXT_V1_5 = "nomic-ai/nomic-embed-text-v1.5"  # HF sentence-transformers id
_NOMIC_OLLAMA_NAME = "nomic-embed-text"  # Ollama tag: nomic-embed-text[:v1.5]
_NOMIC_QUERY_PREFIX = "search_query: "
_NOMIC_DOCUMENT_PREFIX = "search_document: "


def _is_nomic(model: str) -> bool:
    """Whether `model` is nomic-embed-text v1.5 in any packaging — the HF
    sentence-transformers id or an Ollama tag (`nomic-embed-text[:v1.5]`) — all
    the same asymmetric model that needs the search_query:/search_document:
    prefix applied here (neither packaging adds it)."""
    return model == _NOMIC_EMBED_TEXT_V1_5 or model.split(":")[0] == _NOMIC_OLLAMA_NAME


def build_embeddings_model(settings: Settings, model_id: str) -> Embeddings:
    """Build (or return a cached) `Embeddings` client for a
    `"<provider>:<model>"` id. Two providers are supported: `HUGGINGFACE_EMBED`
    (in-process sentence-transformers, the default) and `OLLAMA` (an Ollama
    server, for offloading the RAG embedding model to a separate/GPU process) —
    raises `ValueError` for anything else, same fail-fast spirit as
    `pkg.utils.parse_model_id` on a malformed id, since silently misrouting an
    embedding call is worse than erroring loudly to the (internal,
    best-effort) caller.

    The built client is memoized in `_MODEL_CACHE` keyed by `model_id`: for the
    HuggingFace path loading the weights and probing the Hub is expensive and
    identical for a given id, so it must happen once per process, not once per
    `embed_text` call (which is once per exemplar during a catalog sync); the
    Ollama client is cheap but cached the same way for uniformity.

    Both provider libraries (`langchain_huggingface`/`sentence-transformers`,
    `langchain_ollama`) are deferred imports rather than module-top, so an
    install missing one still imports `ai_gateway`; a resulting `ImportError` is
    caught by `embed_text` like any other failure — degrading to "no embedding
    available" rather than breaking. The HuggingFace client loads (and, on first
    use, downloads) weights in-process; the Ollama client is just an HTTP client
    for `settings.ollama_embed_base_url`, so it needs a running Ollama server.
    """
    provider, model = parse_model_id(model_id)
    provider_enum = parse_provider(provider)
    if provider_enum not in (Provider.HUGGINGFACE_EMBED, Provider.OLLAMA):
        raise ValueError(f"Unsupported embedding provider {provider!r} in {model_id!r}")
    cached = _MODEL_CACHE.get(model_id)
    if cached is not None:
        return cached
    # Guarded so two concurrent first-callers don't both load the weights and
    # then race to publish into `_MODEL_CACHE`, leaving one client orphaned and
    # the per-model lock guarding the wrong instance. Re-check inside the lock.
    with _CACHE_GUARD:
        cached = _MODEL_CACHE.get(model_id)
        if cached is not None:
            return cached
        if provider_enum == Provider.OLLAMA:
            from langchain_ollama import OllamaEmbeddings

            # No validate-on-init: construction must stay cheap/offline (a down
            # server degrades at call time via `embed_text`, not here).
            client: Embeddings = OllamaEmbeddings(
                model=model, base_url=settings.ollama_embed_base_url, validate_model_on_init=False
            )
        else:
            from langchain_huggingface import HuggingFaceEmbeddings

            model_kwargs = {"trust_remote_code": True} if model == _NOMIC_EMBED_TEXT_V1_5 else {}
            client = HuggingFaceEmbeddings(model_name=model, model_kwargs=model_kwargs)
        _MODEL_CACHE[model_id] = client
        _MODEL_LOCKS.setdefault(model_id, threading.Lock())
        return client


def _emit_failure_span(model_id: str, provider: str | None, exc: Exception) -> None:
    """Report a failed embed as an `EMBEDDING_FAILURE` OTel span, which
    `observability.otel`'s exporter turns into an `embedding_failed` score.

    Emitted through the plain OTel API (same as `ai_gateway.tracing.OtelTracer`)
    rather than by calling `observability` — `ai_gateway` must stay independent
    of it. Keyless-is-free: with no SDK configured `get_tracer` returns a no-op
    proxy, so this costs nothing and needs no key. Never raises: reporting a
    failure must not turn a degraded embed into a hard one."""
    try:
        tracer = otel_trace.get_tracer("ai_gateway.embeddings")
        span = tracer.start_span(
            "embedding_failure",
            attributes={
                SPAN_KIND_ATTR: _EMBEDDING_FAILURE_KIND,
                "model_id": model_id,
                "outcome": "failure",
                **({"provider": provider} if provider else {}),
                "error": redact_pii(str(exc))[0],
            },
        )
        span.end()
    except Exception:  # noqa: BLE001 — measurement must never break the traced call
        logger.debug("otel embedding_failure span failed", exc_info=True)


def _encode_locked(model_id: str, client: Embeddings, text: str) -> list[float]:
    """Run one forward pass, serialized per model. Called in a worker thread
    (via `asyncio.to_thread`) so the blocking lock wait never reaches the event
    loop — see `_MODEL_LOCKS` for why the model can't be entered concurrently."""
    with _CACHE_GUARD:
        lock = _MODEL_LOCKS.setdefault(model_id, threading.Lock())
    with lock:
        return client.embed_query(text)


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
        provider: str | None = None
        try:
            provider, model = parse_model_id(model_id)
            client = build_embeddings_model(settings, model_id)
            if _is_nomic(model):
                prefix = _NOMIC_QUERY_PREFIX if is_query else _NOMIC_DOCUMENT_PREFIX
                text = f"{prefix}{text}"
            if parse_provider(provider) == Provider.OLLAMA:
                # Ollama is a server that owns its own concurrency, so it skips
                # the in-process `_MODEL_LOCKS` serialization (which exists only
                # to protect a shared in-process torch model) and uses its async
                # client directly.
                return await client.aembed_query(text)
            # In-process (HuggingFace): serialize per model on a worker thread —
            # not `client.aembed_query`, which would dispatch the sync call to an
            # executor with no mutual exclusion, letting concurrent callers enter
            # the shared model at once (see `_MODEL_LOCKS`).
            return await asyncio.to_thread(_encode_locked, model_id, client, text)
        except Exception as exc:  # noqa: BLE001 — best-effort, caller just skips reuse
            logger.warning("embed_text: model %s failed: %s", model_id, exc)
            # A log line alone isn't enough: the caller degrades to an empty
            # retrieval channel, which reads as "nothing matched" on a dashboard.
            _emit_failure_span(model_id, provider, exc)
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
