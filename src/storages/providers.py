"""FastAPI dependency providers: the single place that decides which
`storages.interface` implementation backs the app. Callers (e.g.
`auth.dependencies`, `api.app`) depend on `UserStore`/
`ChatThreadStore`/`RefreshTokenStore` — never on `PostgresUserStore` or a
session directly — so swapping backends or substituting a fake in tests
means overriding these functions, not touching every call site.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends
from sqlmodel.ext.asyncio.session import AsyncSession

from storages.interface import (
    ChatCacheStore,
    ChatThreadStore,
    DailyStatStore,
    JobCheckpointStore,
    CircuitBreakerStore,
    CriteriaCatalogStore,
    EmbeddingCacheStore,
    EscalationStore,
    EvalCatalogStore,
    EvalRunStore,
    FewShotExampleStore,
    ObjectStore,
    PromptCatalogStore,
    RefreshTokenStore,
    SessionStore,
    ToolCatalogStore,
    ToolDomainCatalogStore,
    TraceStore,
    UploadedFileStore,
    UserStore,
)
from storages.postgres import (
    PostgresChatThreadStore,
    PostgresDailyStatStore,
    PostgresJobCheckpointStore,
    PostgresCriteriaCatalogStore,
    PostgresEmbeddingCacheStore,
    PostgresEscalationStore,
    PostgresEvalCatalogStore,
    PostgresEvalRunStore,
    PostgresFewShotExampleStore,
    PostgresPromptCatalogStore,
    PostgresRefreshTokenStore,
    PostgresSemanticCacheStore,
    PostgresSessionStore,
    PostgresToolCatalogStore,
    PostgresToolDomainCatalogStore,
    PostgresTraceStore,
    PostgresUploadedFileStore,
    PostgresUserStore,
    get_session,
    new_session_factory,
)
from storages.redis import (
    RedisChatCacheStore,
    RedisCircuitBreakerStore,
    get_chat_cache_redis_client,
    get_redis_client,
    get_redis_settings,
)
from storages.rustfs import RustfsObjectStore, get_boto_session


async def get_user_store(session: AsyncSession = Depends(get_session)) -> UserStore:
    return PostgresUserStore(session)


async def get_chat_thread_store(session: AsyncSession = Depends(get_session)) -> ChatThreadStore:
    return PostgresChatThreadStore(session)


async def get_refresh_token_store(
    session: AsyncSession = Depends(get_session),
) -> RefreshTokenStore:
    return PostgresRefreshTokenStore(session)


async def get_uploaded_file_store(
    session: AsyncSession = Depends(get_session),
) -> UploadedFileStore:
    return PostgresUploadedFileStore(session)


async def get_escalation_store_dep(
    session: AsyncSession = Depends(get_session),
) -> EscalationStore:
    """Request-scoped `EscalationStore` for the `/admin` API
    (`api.admin`) — the ordinary `Depends(get_session)` shape, unlike
    the `get_escalation_store` async context manager below, which exists for
    the CLI where there's no ambient request session to inject."""
    return PostgresEscalationStore(session)


async def get_embedding_cache_store_dep(
    session: AsyncSession = Depends(get_session),
) -> EmbeddingCacheStore:
    """Request-scoped `EmbeddingCacheStore` for the `/admin` AI Gateway
    Semantic Cache panel — builds `PostgresSemanticCacheStore` directly
    (not the self-session-opening `PostgresEmbeddingCacheStore` wrapper
    `get_embedding_cache_store` below returns), same ordinary
    `Depends(get_session)` shape as `get_escalation_store_dep`."""
    return PostgresSemanticCacheStore(session)


async def get_session_store_dep(
    session: AsyncSession = Depends(get_session),
) -> SessionStore:
    """Request-scoped `SessionStore` for the `/admin` sessions view — ordinary
    `Depends(get_session)` shape, like `get_escalation_store_dep`. The trace
    *write* path (the OTel Postgres exporter) uses the `get_session_store`
    context manager below instead, having no ambient request session."""
    return PostgresSessionStore(session)


async def get_trace_store_dep(
    session: AsyncSession = Depends(get_session),
) -> TraceStore:
    """Request-scoped `TraceStore` for the `/admin` waterfall reads."""
    return PostgresTraceStore(session)


async def get_daily_stat_store_dep(
    session: AsyncSession = Depends(get_session),
) -> DailyStatStore:
    """Request-scoped `DailyStatStore` for the `/admin` dashboard's historical
    (pre-computed) days — ordinary `Depends(get_session)` shape, like
    `get_trace_store_dep`. The nightly rollup job uses the `get_daily_stat_store`
    context manager below instead, having no ambient request session."""
    return PostgresDailyStatStore(session)


async def get_eval_catalog_store_dep(
    session: AsyncSession = Depends(get_session),
) -> EvalCatalogStore:
    """Request-scoped `EvalCatalogStore` for the `/admin` suite list."""
    return PostgresEvalCatalogStore(session)


async def get_prompt_catalog_store_dep(
    session: AsyncSession = Depends(get_session),
) -> PromptCatalogStore:
    """Request-scoped `PromptCatalogStore` for the `/admin` prompt list —
    ordinary `Depends(get_session)` shape, like `get_eval_catalog_store_dep`.
    The sync path (`just sync-prompts`) uses the `get_prompt_catalog_store`
    context manager below instead, having no ambient request session."""
    return PostgresPromptCatalogStore(session)


async def get_criteria_catalog_store_dep(
    session: AsyncSession = Depends(get_session),
) -> CriteriaCatalogStore:
    """Request-scoped `CriteriaCatalogStore` for the `/admin` case detail
    view's criteria list — ordinary `Depends(get_session)` shape, like
    `get_prompt_catalog_store_dep`. The sync path (`just sync-criteria`)
    uses the `get_criteria_catalog_store` context manager below instead,
    having no ambient request session."""
    return PostgresCriteriaCatalogStore(session)


async def get_eval_run_store_dep(
    session: AsyncSession = Depends(get_session),
) -> EvalRunStore:
    """Request-scoped `EvalRunStore` for triggering runs + reading results."""
    return PostgresEvalRunStore(session)


async def get_tool_catalog_store_dep(
    session: AsyncSession = Depends(get_session),
) -> ToolCatalogStore:
    """Request-scoped `ToolCatalogStore` for the `/admin` Tools list/detail —
    ordinary `Depends(get_session)` shape, like `get_prompt_catalog_store_dep`.
    The router/sync path uses the `get_tool_catalog_store` context manager
    below instead, having no ambient request session."""
    return PostgresToolCatalogStore(session)


async def get_tool_domain_catalog_store_dep(
    session: AsyncSession = Depends(get_session),
) -> ToolDomainCatalogStore:
    """Request-scoped `ToolDomainCatalogStore` for the `/admin` Tool domains
    list/detail — same shape as `get_tool_catalog_store_dep`."""
    return PostgresToolDomainCatalogStore(session)


async def get_few_shot_example_store_dep(
    session: AsyncSession = Depends(get_session),
) -> FewShotExampleStore:
    """Request-scoped `FewShotExampleStore` for the `/admin` Few-shot
    examples list/detail — same shape as `get_tool_catalog_store_dep`."""
    return PostgresFewShotExampleStore(session)


async def get_object_store() -> ObjectStore:
    return RustfsObjectStore(get_boto_session())


def get_chat_cache_store() -> ChatCacheStore | None:
    """None when REDIS_URL is unset — the cache backend is opt-in, same
    keyless-is-free pattern as the provider API keys. Not a FastAPI `Depends`
    provider like the others above: `ai_gateway.gateway.get_gateway()` is a
    plain (non-request-scoped) singleton factory, so this is called directly."""
    settings = get_redis_settings()
    if not settings.url:
        return None
    return RedisChatCacheStore(
        get_chat_cache_redis_client(), ttl_seconds=settings.chat_cache_ttl_seconds
    )


def get_circuit_breaker_store() -> CircuitBreakerStore | None:
    """None unless `CIRCUIT_REDIS_MANAGEMENT` is set — same keyless-is-free
    pattern as `get_chat_cache_store`, and the same reasoning for being a
    plain callable rather than a FastAPI `Depends` provider: its only
    caller, `ai_gateway.gateway.get_gateway()`, is a non-request-scoped
    singleton factory. Deliberately a separate toggle from `REDIS_URL`
    (which only gates the chat-reply cache) so breaker persistence can be
    opted into/out of independently. When enabled, an open circuit survives
    a process restart and is visible to every replica sharing the same
    Redis instance; otherwise each process tracks a model's failures in
    memory only."""
    settings = get_redis_settings()
    if not settings.circuit_redis_management:
        return None
    return RedisCircuitBreakerStore(get_redis_client())


@asynccontextmanager
async def get_escalation_store() -> AsyncIterator[EscalationStore]:
    """A second, structurally different exception to the `Depends`-only
    pattern above (after `get_chat_cache_store`): called from
    `tools.escalation.admin`, the maintenance CLI — deep inside a
    script with no ambient request-scoped session, unlike every other store
    here, there's no FastAPI request to hang a `Depends(get_session)` off
    of. An async context manager (rather than a bare callable) so the
    session it opens stays alive for the caller's `async with` block:
    `async with get_escalation_store() as store: await store.save(...)`."""
    async with new_session_factory()() as session:
        yield PostgresEscalationStore(session)


@asynccontextmanager
async def get_session_store() -> AsyncIterator[SessionStore]:
    """`SessionStore` for the OTel Postgres exporter — same own-session
    reasoning as `get_escalation_store`: the exporter writes spans from a
    background span-processor callback, not a FastAPI request, so there's no
    ambient `Depends(get_session)` to hang off of."""
    async with new_session_factory()() as session:
        yield PostgresSessionStore(session)


@asynccontextmanager
async def get_trace_store() -> AsyncIterator[TraceStore]:
    """`TraceStore` for the OTel Postgres exporter's span/score write path —
    same own-session reasoning as `get_session_store`."""
    async with new_session_factory()() as session:
        yield PostgresTraceStore(session)


@asynccontextmanager
async def get_job_checkpoint_store() -> AsyncIterator[JobCheckpointStore]:
    """`JobCheckpointStore` for `observability.scheduler`'s self-scheduled
    trace-archive job — same own-session reasoning as `get_session_store`:
    a background `asyncio` task started from `lifespan`, not a FastAPI
    request."""
    async with new_session_factory()() as session:
        yield PostgresJobCheckpointStore(session)


@asynccontextmanager
async def get_chat_thread_store_bg() -> AsyncIterator[ChatThreadStore]:
    """`ChatThreadStore` for `observability.daily_stats`'s nightly rollup job
    — same own-session reasoning as `get_session_store`: a background job
    with no ambient request-scoped session to hang a `Depends(get_session)`
    off of. `get_chat_thread_store` above stays the ordinary `Depends`
    provider `/tutor/chat/*` uses — this is a second, differently-shaped
    provider for the same `Protocol`, same relationship as `SessionStore`'s
    `get_session_store_dep` (request-scoped) vs. `get_session_store`
    (own-session) below, just named the other way around since the
    request-scoped form got the bare name first."""
    async with new_session_factory()() as session:
        yield PostgresChatThreadStore(session)


@asynccontextmanager
async def get_daily_stat_store() -> AsyncIterator[DailyStatStore]:
    """`DailyStatStore` for `observability.daily_stats`'s nightly rollup job
    — same own-session reasoning as `get_session_store`."""
    async with new_session_factory()() as session:
        yield PostgresDailyStatStore(session)


@asynccontextmanager
async def get_eval_catalog_store() -> AsyncIterator[EvalCatalogStore]:
    """`EvalCatalogStore` for `just sync-evals` — a CLI with no request
    session, same shape as `get_tool_catalog_store`."""
    async with new_session_factory()() as session:
        yield PostgresEvalCatalogStore(session)


@asynccontextmanager
async def get_prompt_catalog_store() -> AsyncIterator[PromptCatalogStore]:
    """`PromptCatalogStore` for `just sync-prompts` — a CLI with no request
    session, same shape as `get_eval_catalog_store`."""
    async with new_session_factory()() as session:
        yield PostgresPromptCatalogStore(session)


@asynccontextmanager
async def get_criteria_catalog_store() -> AsyncIterator[CriteriaCatalogStore]:
    """`CriteriaCatalogStore` for `just sync-criteria` — a CLI with no
    request session, same shape as `get_prompt_catalog_store`."""
    async with new_session_factory()() as session:
        yield PostgresCriteriaCatalogStore(session)


@asynccontextmanager
async def get_eval_run_store() -> AsyncIterator[EvalRunStore]:
    """`EvalRunStore` for an admin-triggered run executed outside a single
    request lifetime (the run outlives the POST that starts it), so it opens
    its own session like the CLI stores."""
    async with new_session_factory()() as session:
        yield PostgresEvalRunStore(session)


@asynccontextmanager
async def get_tool_catalog_store() -> AsyncIterator[ToolCatalogStore]:
    """`ToolCatalogStore` for the 2-layer tool router and the `just
    sync-tools` catalog sync — an async context manager, same shape and
    reasoning as `get_escalation_store`: both callers (a tool-selection path
    deep in a flow, and a CLI sync job) run with no ambient request-scoped
    session to hang a `Depends(get_session)` off of, so this opens its own
    session for the caller's `async with` block. Callers treat a failure
    (DB unconfigured/unreachable) as "no catalog available" and fall back,
    same best-effort spirit as the embedding cache."""
    async with new_session_factory()() as session:
        yield PostgresToolCatalogStore(session)


@asynccontextmanager
async def get_tool_domain_catalog_store() -> AsyncIterator[ToolDomainCatalogStore]:
    """`ToolDomainCatalogStore` for the 2-layer tool router's Layer 1 and the
    `just sync-tools` catalog sync — same shape and reasoning as
    `get_tool_catalog_store`."""
    async with new_session_factory()() as session:
        yield PostgresToolDomainCatalogStore(session)


@asynccontextmanager
async def get_few_shot_example_store() -> AsyncIterator[FewShotExampleStore]:
    """`FewShotExampleStore` for `examples.retriever.ExampleRetriever`
    and the `just sync-examples` bank sync — same shape and reasoning as
    `get_tool_catalog_store`: both callers (a hint/solution flow call, and a
    CLI sync job) run with no ambient request-scoped session to hang a
    `Depends(get_session)` off of. Callers treat a failure (DB unconfigured/
    unreachable) as "no examples available" and fall back, same best-effort
    spirit as the embedding cache."""
    async with new_session_factory()() as session:
        yield PostgresFewShotExampleStore(session)


def get_embedding_cache_store() -> EmbeddingCacheStore:
    """Builds an `EmbeddingCacheStore` for `ai_gateway.cache.SemanticCache` —
    called from `tools.escalation.agent`. A plain callable, not a
    FastAPI `Depends` provider or an async context manager like
    `get_escalation_store` above — `PostgresEmbeddingCacheStore` opens its
    own short-lived session per `find_similar`/`save`/`delete_by_ref` call
    rather than holding one open across them (there's often a slow model
    call in between the lookup and the save), so there's no session for
    this factory to manage on the caller's behalf. Backed by its own
    `semantic_cache_entries` table, not `tool_escalations` — see
    `storages.postgres.models.SemanticCacheEntry`."""
    return PostgresEmbeddingCacheStore()


async def invalidate_embedding_cache(source_ref: str) -> None:
    """Deletes every semantic-cache entry tagged with `source_ref` — how
    promoting an escalation (`tools.escalation.admin`'s promote
    command) stops a stale cached answer from being served immediately,
    even before a real tool exists to replace it. Best-effort, same as
    every other `PostgresEmbeddingCacheStore` operation."""
    await PostgresEmbeddingCacheStore().delete_by_ref(source_ref)
