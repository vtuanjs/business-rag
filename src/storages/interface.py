"""Storage interfaces — the contract callers (e.g. `auth`) depend on instead
of a concrete database/ORM. Same shape as `ai_gateway.cache.KVCache` /
`ai_gateway.tracing.GatewayTracer`: a `Protocol`, injected in rather than
imported concretely, so a caller (or a test) can swap the backend without
touching call sites. `storages.postgres` is the only implementation today.
"""

from datetime import date, datetime, timedelta
from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from storages.postgres.models import (
    DEFAULT_PENDING_ESCALATION_LIMIT,
    AiTool,
    AiToolDomain,
    AiToolDomainExemplar,
    AiToolExemplar,
    ChatThreadOwner,
    DailyStat,
    EscalationStatus,
    EvalCaseResult,
    EvalCaseRow,
    EvalRun,
    EvalSuite,
    SuiteCaseStatuses,
    ExampleOutputField,
    FewShotExample,
    RefreshToken,
    SemanticCacheEntry,
    SpanKind,
    SyncedCriterion,
    SyncedPrompt,
    SyncedPromptVersion,
    ToolEscalation,
    TraceScore,
    TraceSession,
    TraceSessionKind,
    TraceSpan,
    UploadedFile,
    User,
)
from storages.redis.store import KVCacheEntry


class UserStore(Protocol):
    """Contract for user account persistence."""

    async def get_by_id(self, user_id: int) -> User | None: ...

    async def get_by_ids(self, user_ids: Sequence[int]) -> Sequence[User]: ...

    async def get_by_email(self, email: str) -> User | None: ...

    async def create(self, *, email: str, password: str) -> User: ...


class ChatThreadStore(Protocol):
    """Contract for chat-thread ownership persistence."""

    async def get_owner(self, thread_id: str) -> ChatThreadOwner | None: ...

    async def create_owner(self, *, thread_id: str, user_id: int) -> ChatThreadOwner: ...

    async def set_pinned(self, thread_id: str, pinned: bool) -> ChatThreadOwner | None: ...

    async def rename(self, thread_id: str, title: str) -> ChatThreadOwner | None: ...

    async def delete_owner(self, thread_id: str) -> bool: ...

    async def list_owners_for_user(
        self, user_id: int, *, limit: int, offset: int
    ) -> tuple[Sequence[ChatThreadOwner], bool]: ...

    async def count_created_between(
        self, *, created_after: datetime, created_before: datetime
    ) -> int:
        """Count of `chat_thread_owners` rows with `created_at` in
        `[created_after, created_before)` — `observability.daily_stats`'s
        "threads created" figure for one UTC day."""
        ...


class RefreshTokenStore(Protocol):
    """Contract for refresh-token persistence. One live row per user
    issuance — `rotate` updates a row's `jti`/`expires_at` in place rather
    than inserting a new one, so a stale `jti` from an already-rotated or
    revoked token never matches a row again."""

    async def get_by_jti(self, jti: str) -> RefreshToken | None: ...

    async def create(self, *, user_id: int, jti: str, expires_at: datetime) -> RefreshToken: ...

    async def rotate(
        self, token: RefreshToken, *, jti: str, expires_at: datetime
    ) -> RefreshToken: ...

    async def revoke(self, token: RefreshToken) -> None: ...


class ObjectStore(Protocol):
    """Contract for binary blob storage (uploaded images today). Backed by
    RustFS, an S3-compatible self-hosted object store — see
    `storages.rustfs`, the sibling package to `storages.postgres`."""

    async def put(self, key: str, data: bytes, *, content_type: str) -> None: ...

    async def get(self, key: str) -> tuple[bytes, str]: ...


class UploadedFileStore(Protocol):
    """Contract for uploaded-file ownership metadata — which user uploaded
    a given object key, so `GET /files/{key}` can 404 (not 403) on a
    key the caller doesn't own, same existence-hiding pattern as
    `ChatThreadStore.get_owner`."""

    async def create(
        self, *, user_id: int, object_key: str, content_type: str, size_bytes: int
    ) -> UploadedFile: ...

    async def get_by_key(self, object_key: str) -> UploadedFile | None: ...


class ChatCacheStore(Protocol):
    """Contract for the gateway's exact-match reply cache — same method
    shape as `ai_gateway.cache.KVCache` (matched structurally, so any
    `ChatCacheStore` implementation already satisfies that Protocol without
    importing it). `ai_gateway.gateway.get_gateway()` builds its cache via
    `storages.providers.get_chat_cache_store` — the one deliberate exception
    to `ai_gateway` otherwise not depending on `storages`, justified by
    reusing this project's existing Redis infra instead of a second
    persistence seam. `schema` is the caller's output type for structured
    calls (`None` for plain-text calls) and is part of the cache key, since
    the same messages/model/temperature could be requested under different
    output schemas. Backed by Redis — see `storages.redis`."""

    async def get(
        self,
        messages: Sequence[BaseMessage] | str,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> AIMessage | BaseModel | None: ...

    async def set(
        self,
        messages: Sequence[BaseMessage] | str,
        reply: AIMessage | BaseModel,
        *,
        model_chain: Sequence[str],
        temperature: float,
        schema: type[BaseModel] | None = None,
    ) -> None: ...

    async def list_entries(self, *, cursor: int, count: int) -> tuple[list[KVCacheEntry], int]:
        """Admin-only browse of cached entries via a `SCAN` cursor (never
        `KEYS`, to stay safe against a large keyspace in production) —
        `next_cursor == 0` means the scan is complete. `count` is a hint to
        the backend, not an exact page size."""
        ...

    async def delete_entry(self, key: str) -> bool:
        """Revoke a single cached reply. Returns False if `key` didn't
        exist."""
        ...

    async def clear_all(self) -> int:
        """Revoke every cached reply. Returns the number of keys deleted."""
        ...


class CircuitBreakerStore(Protocol):
    """Contract for persisting per-model circuit breaker state — same method
    shape as `ai_gateway.circuit_breaker.CircuitBreakerStore` (matched
    structurally, so any implementation here already satisfies that
    Protocol without importing it, same pattern as `ChatCacheStore`).
    `ai_gateway.gateway.get_gateway()` builds one via
    `storages.providers.get_circuit_breaker_store` — another deliberate
    exception to `ai_gateway` otherwise not depending on `storages`,
    alongside `get_chat_cache_store`. A breaker loads its snapshot once,
    lazily, on its first `acquire()` call (so a fresh process/replica
    resumes an already-open circuit instead of starting CLOSED) and writes
    through on every state transition. Backed by Redis — see
    `storages.redis.RedisCircuitBreakerStore`."""

    async def get(self, name: str) -> dict[str, Any] | None: ...

    async def set(self, name: str, snapshot: dict[str, Any]) -> None: ...


class EmbeddingCacheStore(Protocol):
    """Contract for the backend `ai_gateway.cache.SemanticCache` persists/
    looks up embeddings+replies against — same method shape as
    `ai_gateway.cache.EmbeddingCacheStore` (matched structurally, so any
    `EmbeddingCacheStore` implementation already satisfies that Protocol
    without importing it, same pattern as `ChatCacheStore` above).
    `storages.providers.get_embedding_cache_store` is the one deliberate
    exception (alongside `get_chat_cache_store`) to `ai_gateway` otherwise
    not depending on `storages` — a caller (e.g.
    `tools.escalation.agent`) builds one via that factory and
    injects it into a `SemanticCache`. Backed by Postgres+pgvector — see
    `storages.postgres.PostgresEmbeddingCacheStore`/`SemanticCacheEntry`, a
    table of its own, deliberately not shared with `ToolEscalation` (see
    that model's docstring for why). `source_ref` is an opaque id a caller
    may attach to a saved entry (e.g. a `ToolEscalation.id`) purely so it can
    later invalidate that entry via `delete_by_ref` — this Protocol doesn't
    interpret it."""

    async def find_similar(
        self, *, namespace: str, embedding: list[float] | None, threshold: float
    ) -> dict[str, Any] | None:
        """Returns `{"payload", "entry_id", "similarity", "source_ref"}` on a
        hit — `ai_gateway.cache.SemanticCache.get` validates `payload` into
        the caller's schema and the rest into `SemanticCacheMatch`."""
        ...

    async def save(
        self,
        *,
        namespace: str,
        embedding: list[float] | None,
        payload: dict[str, Any],
        source_ref: str | None = None,
    ) -> None: ...

    async def delete_by_ref(self, source_ref: str) -> None: ...

    async def list_entries(
        self, *, namespace: str | None, limit: int, offset: int
    ) -> tuple[Sequence[SemanticCacheEntry], bool, int]:
        """Paginated, namespace-filterable browse of the whole cache for
        `/admin`'s Semantic Cache list — distinct from `find_similar`
        (namespace-scoped, embedding-ranked, single best match). Newest
        first. Returns `(rows, has_more, total)`."""
        ...

    async def get_entry(self, entry_id: str) -> SemanticCacheEntry | None: ...

    async def delete_entry(self, entry_id: str) -> bool:
        """Revoke a single cached entry. Returns False if `entry_id` didn't
        exist."""
        ...

    async def clear_all(self, *, namespace: str | None) -> int:
        """Revoke every cached entry, optionally scoped to one `namespace`.
        Returns the number of rows deleted."""
        ...


class ToolCatalogStore(Protocol):
    """Contract for the Layer-2 tool catalog (`storages.postgres.AiTool`) the
    2-layer tool router retrieves against: `retrieve` runs the
    `domain_id`-filtered, embedding-ranked lookup that collapses a domain's
    tools to the top-`limit` most relevant to a query; `upsert`/`prune` keep
    the catalog in sync with the in-code `TOOL_REGISTRY` (called by
    `tools.catalog.sync_tool_catalog`). `retrieve` returns tool
    *names* only — the caller resolves them back to executable tools via
    `tools.TOOL_REGISTRY`, since the callable itself isn't
    persisted. `metadata_filter` is reserved for the deferred multi-tenant
    ACL `WHERE` layer (spec §4) and ignored today. Backed by
    Postgres+pgvector — see `storages.postgres.PostgresToolCatalogStore`."""

    async def retrieve(
        self,
        *,
        domain_id: str,
        embedding: list[float] | None,
        limit: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[str]: ...

    async def get_content_hashes(self) -> dict[str, str]:
        """`{tool_name: content_hash}` for every catalogued tool — the
        last-synced per-tool content hash, which `sync_tool_catalog` compares
        against the in-code `tool_content_hash` to skip unchanged tools. A tool
        absent from the map has never been synced."""
        ...

    async def upsert(
        self,
        *,
        name: str,
        domain_id: str,
        description: str,
        schema_json: dict[str, Any],
        content_hash: str = "",
        tool_metadata: dict[str, Any] | None = None,
    ) -> None: ...

    async def replace_exemplars(
        self, *, tool_name: str, domain_id: str, exemplars: Sequence[tuple[str, list[float] | None]]
    ) -> int:
        """Replace a tool's Layer-2 retrieval exemplars (`ai_tool_exemplars`)
        with the given `(text, embedding)` pairs — a full rewrite per sync.
        `retrieve` ranks a tool by MAX similarity across these; the tool row
        itself has no embedding. Returns how many got a non-`None` embedding."""
        ...

    async def prune(self, keep_names: Sequence[str]) -> int:
        """Delete catalog rows whose `name` is not in `keep_names` (tools
        removed from the code), along with their orphaned exemplars. Returns
        the number of tool rows deleted."""
        ...

    async def list_tools(
        self,
        *,
        domain_id: str | None = None,
        search: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[AiTool], bool, int]:
        """Paginated, filterable browse of the whole catalog for `/admin`'s
        Tools list — distinct from `retrieve` (domain-filtered, embedding-
        ranked, names only). `search` matches `name`/`description`
        case-insensitively. Newest first. Returns `(rows, has_more, total)`,
        `total` being the full filtered count regardless of `limit`/`offset`."""
        ...

    async def get_tool(self, name: str) -> AiTool | None: ...

    async def exemplars_for_tool(self, tool_name: str) -> Sequence[AiToolExemplar]:
        """A tool's Layer-2 exemplars — the `/admin` Tools detail view joins
        these onto `get_tool`'s row."""
        ...

    async def set_enabled(self, name: str, enabled: bool) -> AiTool | None:
        """Flip the admin-owned kill-switch (`PATCH /admin/tools/{name}`).
        `retrieve` excludes disabled tools from Layer 2 ranking. Returns the
        updated row, or `None` if `name` isn't catalogued."""
        ...


class ToolDomainCatalogStore(Protocol):
    """Contract for the Layer-1 domain catalog (`storages.postgres.
    AiToolDomain`) the 2-layer tool router's Layer 1 narrows against before
    `modules.router.RouterModule` confirms one candidate:
    `retrieve` runs a `domain_id IN (allowed_domain_ids)`-filtered,
    embedding-ranked lookup returning the top-`limit` candidate domain ids for
    a query — unlike `ToolCatalogStore.retrieve`, which filters to one
    domain, this searches across every domain a task is allowed to use at
    once, since Layer 1 doesn't know the domain yet. `upsert`/`prune` keep
    the catalog in sync with the in-code `ToolDomain` taxonomy (called by
    `tools.catalog.sync_tool_catalog`). Backed by Postgres+pgvector
    — see `storages.postgres.PostgresToolDomainCatalogStore`."""

    async def retrieve(
        self, *, allowed_domain_ids: list[str], embedding: list[float] | None, limit: int
    ) -> list[str]: ...

    async def upsert(self, *, domain_id: str, description: str) -> None: ...

    async def replace_exemplars(
        self, *, domain_id: str, exemplars: Sequence[tuple[str, list[float] | None]]
    ) -> int:
        """Replace a domain's Layer-1a retrieval exemplars
        (`ai_tool_domain_exemplars`) with the given `(text, embedding)` pairs —
        a full rewrite per sync. `retrieve` ranks a domain by MAX similarity
        across these; the domain row itself has no embedding. Returns how many
        got a non-`None` embedding."""
        ...

    async def get_catalog_hashes(self) -> dict[str, str]:
        """`{domain_id: catalog_hash}` for every catalogued domain — the
        last-synced per-domain content hash, which `sync_tool_catalog` compares
        against the in-code `domain_content_hash` to skip unchanged domains. A
        domain absent from the map has never been synced."""
        ...

    async def set_catalog_hash(self, domain_id: str, content_hash: str) -> None:
        """Record the content hash a domain was just synced at (no-op if the
        domain row is absent)."""
        ...

    async def prune(self, keep_domain_ids: Sequence[str]) -> int:
        """Delete catalog rows whose `domain_id` is not in `keep_domain_ids`
        (domains removed from the code), along with their orphaned exemplars.
        Returns the number of domain rows deleted."""
        ...

    async def list_domains(self) -> Sequence[AiToolDomain]:
        """Every catalogued domain for `/admin`'s Tool domains list — one row
        per `ToolDomain`, small enough to return unpaginated, same shape as
        `PromptCatalogStore.list_prompts`."""
        ...

    async def get_domain(self, domain_id: str) -> AiToolDomain | None: ...

    async def exemplars_for_domain(self, domain_id: str) -> Sequence[AiToolDomainExemplar]:
        """A domain's Layer-1a exemplars — the `/admin` Tool domains detail
        view joins these onto `get_domain`'s row."""
        ...

    async def set_enabled(self, domain_id: str, enabled: bool) -> AiToolDomain | None:
        """Flip the admin-owned kill-switch (`PATCH
        /admin/tool-domains/{domain_id}`). `retrieve` excludes disabled
        domains from Layer 1a candidates. Returns the updated row, or `None`
        if `domain_id` isn't catalogued."""
        ...


class PromptCatalogStore(Protocol):
    """Contract for the DB prompt catalog synced from source (`just
    sync-prompts`, `data/prompts/*.yaml` via `prompts.loader.all_prompts`):
    upsert a prompt by `content_hash`, list/read the catalog for a future
    admin dashboard, and prune rows for removed prompt files. Same
    incremental-sync shape as `FewShotExampleStore`/`EvalCatalogStore`,
    minus any embedding column — prompts aren't retrieved by similarity, and
    the DB is never read back into a live call (`prompts.loader` reads the
    YAML files directly at runtime)."""

    async def get_content_hashes(self) -> dict[str, str]:
        """`{name: content_hash}` for every catalogued prompt — the
        last-synced content hash, which `sync_prompts` compares against each
        file's current hash to skip unchanged prompts."""
        ...

    async def upsert_prompt(self, prompt: SyncedPrompt) -> None:
        """Upserts by `prompt.name`. When it overwrites an existing row
        whose `content_hash` differs from the new one, the row being
        replaced is archived into a `SyncedPromptVersion` first — this is
        the one place prompt version history is created."""
        ...

    async def list_prompts(self) -> Sequence[SyncedPrompt]: ...

    async def get_prompt(self, name: str) -> SyncedPrompt | None: ...

    async def list_versions(self, name: str) -> Sequence[SyncedPromptVersion]:
        """A prompt's archived versions, newest first by `archived_at`."""
        ...

    async def prune(self, keep_names: Sequence[str]) -> int:
        """Delete catalog rows whose `name` is not in `keep_names` (prompt
        files removed from `data/prompts/`). Returns the number of rows
        deleted."""
        ...


class CriteriaCatalogStore(Protocol):
    """Contract for the DB criteria catalog synced from source (`just
    sync-criteria`, `evals.runner.Criterion` + its `JUDGE_RUBRICS`/
    `CODE_CRITERION_DESCRIPTIONS`/`CRITERION_THRESHOLDS` dicts): upsert a
    criterion by `content_hash`, list the catalog for `/admin`'s case detail
    view, and prune rows for criteria removed from the enum. Same
    incremental-sync shape as `PromptCatalogStore` — code stays the runtime
    source of truth (`evals.runner.criterion_description`), this is a
    browsable mirror only."""

    async def get_content_hashes(self) -> dict[str, str]:
        """`{id: content_hash}` for every catalogued criterion — the
        last-synced content hash, which `sync_criteria` compares against
        each criterion's current hash to skip unchanged ones."""
        ...

    async def upsert_criterion(self, criterion: SyncedCriterion) -> None: ...

    async def list_criteria(self) -> Sequence[SyncedCriterion]: ...

    async def prune(self, keep_ids: Sequence[str]) -> int:
        """Delete catalog rows whose `id` is not in `keep_ids` (criteria
        removed from `evals.runner.Criterion`). Returns the number of rows
        deleted."""
        ...


class FewShotExampleStore(Protocol):
    """Contract for the dynamic few-shot example bank
    (`storages.postgres.FewShotExample`): `retrieve` runs an embedding-ranked
    lookup over questions that have a non-null `output_field`, returning the
    top-`limit` nearest examples; `upsert`/`prune` keep the bank in sync with
    the in-code `examples.bank.EXAMPLES` (called by
    `examples.catalog.sync_examples`, the `just sync-examples` ops
    step — same shape as `just sync-tools`). One row per question: a
    question with only a `hint_output` is invisible to a `SOLUTION` retrieve
    and vice versa. `domain_id`/`grade_in`/`school` optionally scope
    `retrieve` before ranking, same filter-then-rank shape as the tool
    router's `domain_id`-scoped catalogs. Backed by Postgres+pgvector — see
    `storages.postgres.PostgresFewShotExampleStore`."""

    async def retrieve(
        self,
        *,
        output_field: ExampleOutputField,
        embedding: list[float] | None,
        limit: int,
        domain_id: str | None = None,
        grade_in: list[str] | None = None,
        school: str | None = None,
    ) -> list[dict[str, Any]]:
        """`[{"question": str, "output": dict}, ...]` ranked by cosine
        similarity of `question` to `embedding`, restricted to rows where
        `output_field` is non-null. `domain_id` is a hard filter when given
        — a row belongs to exactly one domain or none. `school`, when
        given, additionally restricts to rows whose `school` column equals
        the value *or is NULL* (a NULL `school` marks a
        generically-applicable example, not "unknown," so it stays eligible
        for every requested value rather than only surfacing when the
        caller passes no filter at all). `grade_in`, when given, restricts
        to rows whose `grade` is NULL *or* a member of the list — the
        caller (`ExampleRetriever`) is responsible for expanding one
        requested grade into "every grade at or below it" via
        `examples.grades.GRADES` before calling this, since ordering
        `grade`'s plain string values is not this layer's job. When
        `grade_in` is given, it *also* becomes the primary sort key ahead
        of similarity: the last (highest, i.e. requested) grade in the
        list ranks best, each grade below it ranks progressively worse,
        and a NULL-grade (generic) row ranks worst — so a grade-10 query
        prefers a grade-10-authored example over a grade-8 or generic one
        for the same question, falling back to lower grades only when
        nothing at the requested grade is close enough. Cosine similarity
        is the tiebreaker within a priority tier, and the only sort key
        when `grade_in` is `None`. `None` (the default for all three)
        leaves that dimension unscoped. `[]` when `embedding` is `None` (no
        query embedding available — the caller degrades to "no examples")
        or nothing matches."""
        ...

    async def get_content_hashes(self) -> dict[str, str]:
        """`{key: content_hash}` for every banked example — the last-synced
        content hash, which `sync_examples` compares against the in-code hash
        to skip unchanged examples. A key absent from the map has never been
        synced."""
        ...

    async def upsert(
        self,
        *,
        key: str,
        question: str,
        hint_output: dict[str, Any] | None,
        solution_output: dict[str, Any] | None,
        embedding: list[float] | None,
        content_hash: str = "",
        domain_id: str | None = None,
        grade: str | None = None,
        school: str | None = None,
    ) -> None: ...

    async def prune(self, keep_keys: Sequence[str]) -> int:
        """Delete bank rows whose `key` is not in `keep_keys` (examples
        removed from the code). Returns the number of rows deleted."""
        ...

    async def list_examples(
        self,
        *,
        has_hint: bool | None = None,
        has_solution: bool | None = None,
        search: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[FewShotExample], bool, int]:
        """Paginated, filterable browse of the whole bank for `/admin`'s
        Few-shot examples list — distinct from `retrieve` (embedding-ranked).
        `has_hint`/`has_solution` filter on whether that output column is
        populated; `search` matches `key`/`question` case-insensitively.
        Newest first. Returns `(rows, has_more, total)`."""
        ...

    async def get_example(self, key: str) -> FewShotExample | None: ...


class EscalationStore(Protocol):
    """Contract for the `tool_escalations` audit trail — a computational
    question none of the domain tool domains could answer with their own
    tools, and the stronger-model, thinking-mode answer generated instead.
    See `storages.postgres.models.ToolEscalation` for field meanings. Pure
    record-keeping: reuse of a semantically similar prior answer is a
    separate concern, handled by `EmbeddingCacheStore`/`SemanticCacheEntry`
    (linked only loosely via `source_ref`, never through this Protocol).
    `list_pending`/`mark_promoted`/`delete` back the maintenance CLI
    (`tools.escalation.admin`, `just list-escalations` /
    `promote-escalation` / `delete-escalation`); `list_all`/`get`/`update`
    back the `/admin` review UI (`api.admin`)."""

    async def save(
        self,
        *,
        tool_domain: str,
        question: str,
        model_chain: list[str],
        thinking_budget_tokens: int,
        reply_schema: str,
        reply_payload: dict[str, Any],
        thread_id: str | None,
        user_id: int | None,
        request_id: str | None,
    ) -> ToolEscalation: ...

    async def list_pending(
        self, *, tool_domain: str | None = None, limit: int = DEFAULT_PENDING_ESCALATION_LIMIT
    ) -> list[ToolEscalation]: ...

    async def list_all(
        self,
        *,
        status: EscalationStatus | None = None,
        source: str | None = None,
        tool_domain: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[ToolEscalation], bool, int]: ...

    async def get(self, escalation_id: str) -> ToolEscalation | None: ...

    async def update(
        self,
        escalation_id: str,
        *,
        name: str | None = None,
        status: EscalationStatus | None = None,
    ) -> ToolEscalation | None: ...

    async def mark_promoted(self, escalation_id: str) -> ToolEscalation | None: ...

    async def delete(self, escalation_id: str) -> bool: ...


class SessionStore(Protocol):
    """Contract for `trace_sessions` — one row per logical interaction, the
    root every span/score hangs off. See `storages.postgres.models.
    TraceSession` for field meanings. A root session is opened by
    `api.service` (chat/hint/solution) or the eval runner; the OTel
    Postgres exporter updates roll-ups on end. `list`/`get` back the `/admin`
    sessions view; `list`'s `user_id` filter is a plain column match — no
    join against `users` needed."""

    async def create(self, session: TraceSession) -> TraceSession: ...

    async def finish(
        self,
        session_id: str,
        *,
        ended_at: datetime,
        total_cost_usd: float | None,
        total_tokens: int | None,
        span_count: int,
    ) -> None: ...

    async def list(
        self,
        *,
        kind: TraceSessionKind | None = None,
        user_id: int | None = None,
        thread_id: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TraceSession], bool, int]: ...

    async def get(self, session_id: str) -> TraceSession | None: ...

    async def stamp_archived(
        self,
        *,
        started_after: datetime,
        started_before: datetime,
        archive_key: str,
        archived_at: datetime,
    ) -> int:
        """Bulk-mark every session in `[started_after, started_before)` as
        archived — called by `observability.archive` (ADR 0010) once it has
        verified that day's `trace_spans`/`trace_scores` partitions are
        safely exported to RustFS and dropped, so `/admin`'s session detail
        stops querying rows that no longer exist. Returns the row count
        stamped."""
        ...

    async def count_created_between(
        self, *, started_after: datetime, started_before: datetime
    ) -> int:
        """Count of `trace_sessions` rows with `started_at` in
        `[started_after, started_before)` — `observability.daily_stats`'s
        "sessions created" figure for one UTC day."""
        ...


class JobCheckpointStore(Protocol):
    """Contract for `job_checkpoints` — a durable, two-phase claim/complete
    marker for a named self-scheduled job's daily run
    (`storages.postgres.models.JobCheckpoint`). Used by `observability.scheduler`
    for the trace-archive job (ADR 0010) so its own catch-up-at-startup/poll
    loop doesn't need bespoke persistence, multiple processes can't both run
    the same day's job at once, *and* a crashed/failed run doesn't strand
    the day unretried until tomorrow — a claim that never completes becomes
    stealable again after `stale_after`."""

    async def claim_daily_run(self, name: str, run_date: date, *, stale_after: timedelta) -> bool:
        """Attempts to claim `name`'s run for `run_date` for the caller to
        execute now. Returns `True` if this call performed the claim (the
        caller should run the job, then call `mark_completed`); `False` if
        `run_date` is already completed, or claimed by someone (this
        process on an earlier tick, or a concurrent one) within the last
        `stale_after` — presumably still running it."""
        ...

    async def mark_completed(self, name: str, run_date: date) -> None:
        """Marks a previously-claimed `(name, run_date)` as done. Never
        called if the job raised — leaving `completed_at` unset is what
        makes the claim eligible to be stolen and retried."""
        ...


class TraceStore(Protocol):
    """Contract for `trace_spans`/`trace_scores`. `add_spans`/`add_scores` are
    the OTel Postgres exporter's bulk write path; the `*_for_session` reads
    back a session's waterfall for `/admin`. Kept separate from `SessionStore`
    so the exporter can append spans without touching session lifecycle.
    `list_spans` backs the flat, cross-session observation list (Langfuse's
    "Tracing" table — one row per span, not per session)."""

    async def add_spans(self, spans: Sequence[TraceSpan]) -> None: ...

    async def add_scores(self, scores: Sequence[TraceScore]) -> None: ...

    async def spans_for_session(self, session_id: str) -> Sequence[TraceSpan]: ...

    async def scores_for_session(self, session_id: str) -> Sequence[TraceScore]: ...

    async def list_spans(
        self,
        *,
        kind: SpanKind | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TraceSpan], bool]: ...

    async def thread_ids_for_sessions(self, session_ids: Sequence[str]) -> dict[str, str | None]:
        """`{session_id: thread_id}` for each id in `session_ids` — batched
        lookup so the flat span list (`list_spans`) can show a span's owning
        thread without an N+1 query per row."""
        ...

    async def aggregate_for_sessions(self, session_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """`{session_id: {"span_count": int, "total_cost_usd": float | None,
        "total_tokens": int | None}}` for each id in `session_ids`, computed
        live from `trace_spans` (`SUM`/`COUNT` grouped by `session_id`) rather
        than read off `TraceSession`'s own roll-up columns — those are left
        `None`/`0` at session-close time (`observability.otel.open_session`)
        since spans are still being written by fire-and-forget background
        tasks when the session ends, so they're never a reliable source.
        `total_cost_usd`/`total_tokens` are `None` (not `0`) when no span in
        the session carries a value, matching `TraceSpan`'s own null-means-
        "not applicable to this span kind" convention. A session id with no
        spans yet is simply absent from the returned dict."""
        ...

    async def aggregate_tokens_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, Any]:
        """Aggregates `MODEL_ATTEMPT` `trace_spans` (the only kind carrying
        `model_id`/tokens/cost) started in `[started_after, started_before)`,
        both overall and broken down per `"provider:model"` —
        `observability.daily_stats`'s source query for one UTC day. Returns
        `{"total_input_tokens": int, "total_output_tokens": int,
        "total_cost_usd": float, "models": [{"model_id": str,
        "provider": str | None, "input_tokens": int, "output_tokens": int,
        "cost_usd": float, "success_calls": int, "error_calls": int}, ...]}`
        — zeros/empty list when no span in range carries a `model_id`.
        `success_calls`/`error_calls` count spans by `TraceSpan.outcome`
        (`"success"` vs. anything else — `"failure"`/`"skipped_circuit_open"`);
        a span with no `outcome` set counts toward neither."""
        ...


class DailyStatStore(Protocol):
    """Contract for `daily_stats` — one rollup row per UTC day, computed by
    `observability.daily_stats` (the nightly job, self-scheduled via
    `observability.scheduler.run_daily_stats_if_due`, same two-phase-claim
    shape as the trace-archive job, ADR 0010). `upsert` is idempotent on
    `date` so a re-run (backfill, or a stolen stale claim) overwrites rather
    than duplicates."""

    async def upsert(self, stat: DailyStat) -> None: ...

    async def get(self, day: str) -> DailyStat | None: ...

    async def list_range(self, start_day: str, end_day: str) -> Sequence[DailyStat]:
        """Every `daily_stats` row with `date` in `[start_day, end_day]`
        (both `YYYYMMDD`, inclusive), ordered oldest-first — the `/admin`
        dashboard's source for every day except today, whose row doesn't
        exist yet (the nightly job only computes a day once it's over)."""
        ...


class EvalCatalogStore(Protocol):
    """Contract for the DB catalog synced from source (`just sync-evals`):
    upsert a suite plus its cases by `content_hash` (diff + write, no
    embedding — eval cases aren't embedded), and read the catalog for the
    dashboard. Same incremental-sync shape as `ToolCatalogStore` /
    `FewShotExampleStore`, minus the vector column."""

    async def upsert_suite(self, suite: EvalSuite, cases: Sequence[EvalCaseRow]) -> None: ...

    async def create_suite(self, suite: EvalSuite, cases: Sequence[EvalCaseRow]) -> None:
        """Insert a brand-new, admin-named suite (`POST /admin/datasets/
        import`) — unlike `upsert_suite`, this never matches/replaces an
        existing suite by name; the caller (`api.admin`) is responsible for
        rejecting a name collision before calling this. Kept separate from
        `upsert_suite` because that method's contract is specifically the
        content-hash-skip sync path (`just sync-evals`), which an import
        doesn't participate in."""
        ...

    async def delete_suite(self, suite_id: str) -> bool:
        """Delete a suite and its cases. Returns False if `suite_id` didn't
        exist. Callers (`api.admin`) are responsible for blocking deletion of
        the code-sourced `golden-set` suite — this layer has no opinion on
        suite provenance."""
        ...

    async def list_suites(self) -> Sequence[EvalSuite]: ...

    async def get_suite(self, suite_id: str) -> EvalSuite | None: ...

    async def cases_for_suite(self, suite_id: str) -> Sequence[EvalCaseRow]: ...


class EvalRunStore(Protocol):
    """Contract for admin-triggered eval runs (`POST /admin/evals/runs`) and
    their results. `create_run` records the admin's model selection; the
    runner streams `add_result` per case; `finish_run` denormalizes the
    aggregates. `list_runs`/`get_run`/`results_for_run` back the results
    views; `case_statuses_for_suite`/`history_for_case` back the test-case-
    first dashboard view (status per case, and one case's history across
    every run of the suite)."""

    async def create_run(self, run: EvalRun) -> EvalRun: ...

    async def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        passed_count: int,
        total_count: int,
        criterion_means: dict[str, float],
        ended_at: datetime,
    ) -> None: ...

    # Idempotent on (result.run_id, result.case_id) — upserts in place rather
    # than inserting a duplicate, so a redelivered/retried case task is safe.
    async def add_result(self, result: EvalCaseResult) -> None: ...

    async def list_runs(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[EvalRun], bool]: ...

    async def get_run(self, run_id: str) -> EvalRun | None: ...

    # Suite-name variants of the two methods above, each a single joined
    # query (LEFT JOIN — a run outlives its suite being re-synced/renamed, so
    # `None` covers a suite that's since been removed from the catalog)
    # rather than a second round trip. Kept separate from `list_runs`/
    # `get_run` because those two are also called from `evals.tasks`'
    # reconcile/stale-run logic, which has no use for the suite's name —
    # only the `/admin` display does.
    async def list_runs_with_suite_name(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[tuple[EvalRun, str | None]], bool, int]: ...

    async def get_run_with_suite_name(self, run_id: str) -> tuple[EvalRun, str | None] | None: ...

    async def results_for_run(self, run_id: str) -> Sequence[EvalCaseResult]: ...

    async def case_statuses_for_suite(self, suite_id: str) -> SuiteCaseStatuses: ...

    # `EvalCaseResult` is None for a still-RUNNING run that hasn't scored this
    # case yet — included so a just-triggered run shows up as a pending row
    # immediately, rather than only appearing once it has a result.
    async def history_for_case(
        self, suite_id: str, case_id: str
    ) -> Sequence[tuple[EvalRun, EvalCaseResult | None]]: ...
