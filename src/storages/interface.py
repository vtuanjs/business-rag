"""Storage interfaces — the contract callers (e.g. `auth`) depend on instead
of a concrete database/ORM. Same shape as `ai_gateway.cache.KVCache` /
`ai_gateway.tracing.GatewayTracer`: a `Protocol`, injected in rather than
imported concretely, so a caller (or a test) can swap the backend without
touching call sites. `storages.postgres` is the only implementation today.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from storages.postgres.models import (
    AiTool,
    AiToolDomain,
    AiToolDomainExemplar,
    AiToolExemplar,
    ChatMessageFeedback,
    ChatThreadOwner,
    Chunk,
    ChunkArtifact,
    ChunkEntity,
    DailyStat,
    Document,
    DocumentAcl,
    DocumentAclPrincipalType,
    DocumentFile,
    DriftReport,
    Entity,
    EntityAlias,
    EntityRelation,
    EvalCaseResult,
    EvalCaseRow,
    EvalRun,
    EvalSuite,
    Experiment,
    ExperimentAssignment,
    ExperimentStatus,
    FineTuneJob,
    FineTuneJobStatus,
    SuiteCaseStatuses,
    FeedbackRating,
    Figure,
    IngestionJob,
    LlmUsage,
    RefreshToken,
    RetrievalEvalCaseResult,
    RetrievalEvalCaseRow,
    RetrievalEvalRun,
    RetrievalEvalSuite,
    TrainingExample,
    TrainingExampleStatus,
    SemanticCacheEntry,
    SyncedCriterion,
    SyncedPrompt,
    SyncedPromptVersion,
    TraceScore,
    TraceSession,
    TraceSessionKind,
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


class ChatFeedbackStore(Protocol):
    """Contract for thumbs feedback on a chat message (`chat_message_feedback`)
    — the capture half of the "feedback loops (thumbs → training data)" LLMOps
    item. `feedback.harvest` reads it back (`list_recent`) to curate training
    examples, and `observability.drift` counts it (`counts_by_rating`) as a
    quality signal."""

    async def upsert_feedback(
        self,
        *,
        thread_id: str,
        message_index: int,
        rating: FeedbackRating,
        comment: str | None,
        created_by: int,
    ) -> ChatMessageFeedback:
        """Insert a new rating, or update the existing one in place if this
        user already rated this exact `(thread_id, message_index)` —
        one live row per user per message, not an accumulating history."""
        ...

    async def list_recent(
        self, *, created_after: datetime | None = None, limit: int
    ) -> Sequence[ChatMessageFeedback]:
        """Most-recent-first feedback rows, optionally only those created at
        or after `created_after` — `feedback.harvest`'s incremental read."""
        ...

    async def counts_by_rating(
        self, *, created_after: datetime, created_before: datetime
    ) -> dict[str, int]:
        """`{"UP": n, "DOWN": n}` for feedback created in
        `[created_after, created_before)` — the thumbs-down-rate signal
        `observability.drift` compares across windows."""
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

    async def delete(self, key: str) -> None:
        """Removes a blob. A no-op (not an error) if `key` doesn't exist,
        matching S3-compatible `delete_object` semantics."""
        ...


class UploadedFileStore(Protocol):
    """Contract for uploaded-file ownership metadata — which user uploaded
    a given object key, so `GET /files/{key}` can 404 (not 403) on a
    key the caller doesn't own, same existence-hiding pattern as
    `ChatThreadStore.get_owner`."""

    async def create(
        self, *, user_id: int, object_key: str, content_type: str, size_bytes: int
    ) -> UploadedFile: ...

    async def get_by_key(self, object_key: str) -> UploadedFile | None: ...

    async def delete_by_key(self, object_key: str) -> None:
        """Removes the ownership row for a key whose blob is being deleted
        elsewhere (`api.documents`'s `DELETE /documents/{id}`) — without
        this, `GET /files/{key}` would find a metadata row pointing at a
        blob that's already gone and 500 instead of 404ing. A no-op if
        `object_key` doesn't exist."""
        ...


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
    not depending on `storages` — a caller above `ai_gateway` builds one via
    that factory and injects it into a `SemanticCache`. No live call path
    does so today (ADR 0006 — dormant, reusable infra). Backed by
    Postgres+pgvector — see
    `storages.postgres.PostgresEmbeddingCacheStore`/`SemanticCacheEntry`, a
    table of its own. `source_ref` is an opaque id a caller
    may attach to a saved entry purely so it can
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
    persisted. Backed by Postgres+pgvector — see
    `storages.postgres.PostgresToolCatalogStore`."""

    async def retrieve(
        self,
        *,
        domain_id: str,
        embedding: list[float] | None,
        limit: int,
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

    async def enabled_domain_ids(self, allowed_domain_ids: Sequence[str]) -> list[str]:
        """The subset of `allowed_domain_ids` an admin hasn't killed, sorted by
        id — the candidate list Layer 1b confirms one of.

        Deliberately a plain `SELECT`, not an embedding-ranked search: the
        taxonomy is a handful of domains, always fewer than the candidate
        budget an LLM can weigh, so vector-narrowing it returned every domain
        anyway while costing an embedding pass and a vector query per turn.
        Layer 2 (`ToolCatalogStore.retrieve`) is where retrieval earns its
        keep — a domain can hold hundreds of tools."""
        ...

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
    incremental-sync shape as `EvalCatalogStore`,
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


class DocumentStore(Protocol):
    """Contract for `documents` — one row per knowledge-base entry, now a
    *container* of one or more `DocumentFile`s (`ingestion.sync`). ACL and
    retrieval scope are document-level; per-file identity/dedup lives on
    `DocumentFileStore`. `Document.status` is an aggregate rolled up from the
    container's files."""

    async def create(self, document: Document) -> Document:
        """Insert a new document container (plain insert — a container has no
        per-file `source_uri` to dedup on)."""
        ...

    async def get(self, document_id: str) -> Document | None: ...

    async def list_documents(
        self, *, collection_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[Document], bool, int]: ...

    async def set_status(
        self, document_id: str, *, status: str, page_count: int | None = None
    ) -> Document | None:
        """Persist the container's aggregate status (rolled up from its files
        by `ingestion.status.aggregate_document_status`)."""
        ...

    async def rename(self, document_id: str, title: str) -> Document | None: ...

    async def delete(self, document_id: str) -> bool:
        """Delete one document row, plus every row derived from it —
        `entity_relations`/`entities`, `chunks`, `figures`, `ingestion_jobs`,
        `document_acl`, `document_files` — none of which cascade at the DB
        level, so this deletes them explicitly (same shape as
        `EvalCatalogStore.delete_suite`). Returns False if `document_id`
        didn't exist. The caller (`api.documents`) is responsible for deleting
        every file's blobs (original uploads + any figure crops) from
        `ObjectStore` — this layer has no object-store handle."""
        ...

    async def grant_acl(
        self, document_id: str, *, principal_type: DocumentAclPrincipalType, principal_id: str
    ) -> DocumentAcl:
        """Grant one principal access to a document (`POST /admin/documents/
        {id}/acl`). Not deduped — granting the same principal twice creates
        two rows, harmless since the filter is an `EXISTS` OR, not a count."""
        ...

    async def revoke_acl(self, acl_id: str) -> bool:
        """Revoke one grant by its own id. Returns False if it didn't
        exist."""
        ...

    async def list_acl(self, document_id: str) -> Sequence[DocumentAcl]:
        """Every principal currently granted access to a document."""
        ...


class DocumentFileStore(Protocol):
    """Contract for `document_files` — the per-file (sub-document) ingestion
    unit within a `Document` container. `source_uri`/`content_hash` are the
    identity/dedup anchors (moved off `Document` when a document could hold
    more than one file); `ingestion.sync` skips re-embedding a file whose
    `content_hash` is unchanged."""

    async def create(self, document_file: DocumentFile) -> DocumentFile: ...

    async def get(self, document_file_id: str) -> DocumentFile | None: ...

    async def get_by_source_uri(self, source_uri: str) -> DocumentFile | None: ...

    async def list_for_document(self, document_id: str) -> Sequence[DocumentFile]: ...

    async def rename(self, document_file_id: str, title: str) -> DocumentFile | None: ...

    async def set_valid_from(
        self, document_file_id: str, valid_from: date | None
    ) -> DocumentFile | None:
        """Set the file's as-of date. Only reaches retrieval once the file is
        re-ingested (the date is embedded via `Chunk.context_header`)."""
        ...

    async def mark_superseded(
        self, document_file_id: str, *, superseded_by_id: str
    ) -> DocumentFile | None:
        """Point a file at its replacement: excluded from retrieval, rows
        retained. Raises `ValueError` if a file would supersede itself."""
        ...

    async def set_status(
        self,
        document_file_id: str,
        *,
        status: str,
        content_hash: str | None = None,
        page_count: int | None = None,
    ) -> DocumentFile | None: ...

    async def delete_with_children(self, document_file_id: str) -> bool:
        """Delete one file's derived rows (chunks/figures/entities/relations/
        ingestion jobs, keyed on `document_file_id`) plus the file row,
        leaving sibling files untouched. Returns False if the file didn't
        exist. The caller deletes the file's blobs from `ObjectStore`."""
        ...


class ChunkStore(Protocol):
    """Contract for `chunks` — the retrieval unit. `dense_search`/
    `sparse_search` back `retrieval.dense`/`retrieval.sparse`;
    `replace_for_document_file` is `ingestion.sync`'s per-file
    rewrite-on-change step (never a partial update — a file's chunk
    boundaries can shift on any re-ingest — and scoped to one file so a
    sibling file's chunks survive)."""

    async def replace_for_document(self, document_id: str, chunks: Sequence[Chunk]) -> None: ...

    async def replace_for_document_file(
        self, document_file_id: str, chunks: Sequence[Chunk]
    ) -> None: ...

    async def list_for_document(
        self,
        document_id: str,
        *,
        document_file_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[Sequence[Chunk], int]:
        """A document's chunks in `(document_file_id, ordinal)` order, plus
        the total — the read side of `/admin`'s chunk inspector. Paged
        because a large document's chunks are far too many (and too big,
        carrying full text) to serialize in one response.

        Read-only by design: chunks are derived from their file and are
        rewritten wholesale on every re-ingest, so there is no `update`
        counterpart here (ADR 0019)."""
        ...

    async def dense_search(
        self,
        *,
        embedding: list[float] | None,
        limit: int,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Cosine-distance-ranked chunks (lower distance = closer) —
        `[]` when `embedding` is `None`. `principal_ids`, when given
        (even `[]`), fails closed via `document_acl` — a document with no
        matching ACL row is excluded; `None` skips the ACL join entirely.
        `document_ids`, when given, restricts results to those documents
        (web's "Document" header filter); `None` means every document."""
        ...

    async def sparse_search(
        self,
        *,
        query: str,
        limit: int,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Postgres full-text search (`ts_rank`, higher = more relevant) —
        raises `NotImplementedError` on a non-Postgres dialect (no silent
        fallback). `document_ids` restricts to those documents, as in
        `dense_search`."""
        ...


class ChunkArtifactStore(Protocol):
    """Contract for `chunk_artifacts` — the content-addressed cache of
    ingestion's per-chunk/per-figure LLM output (ADR 0023). Batch-shaped on
    purpose: a pass looks up every chunk's key in one round-trip before
    deciding which chunks still need a model call, then writes back the
    misses it filled in one more. Per-key calls would put N queries on the
    critical path of a pipeline whose whole point here is to get cheaper."""

    async def get_many(self, cache_keys: Sequence[str]) -> dict[str, dict]:
        """Maps each *found* key to its payload; missing keys are simply
        absent, so the caller's miss set is `keys - result.keys()`."""
        ...

    async def put_many(self, artifacts: Sequence[ChunkArtifact]) -> None:
        """Inserts freshly computed artifacts, ignoring any whose `cache_key`
        a concurrent run already wrote — two files ingesting in parallel can
        contain the same chunk text, and losing that race is a cache hit next
        time, not an error worth failing an ingest over."""
        ...


class FigureStore(Protocol):
    """Contract for `figures` — cropped+captioned images extracted from a
    source document (`ingestion.figures`), linked onto their nearest chunk
    by `figure_key`."""

    async def replace_for_document(self, document_id: str, figures: Sequence[Figure]) -> None: ...

    async def replace_for_document_file(
        self, document_file_id: str, figures: Sequence[Figure]
    ) -> None: ...

    async def get_by_key(self, object_key: str) -> Figure | None: ...

    async def list_for_document(self, document_id: str) -> Sequence[Figure]:
        """Every figure row for a document — `api.documents`'s
        `DELETE /documents/{id}` reads this first, before the cascade delete,
        to know which `ObjectStore` keys to clean up."""
        ...

    async def list_for_document_file(self, document_file_id: str) -> Sequence[Figure]:
        """Every figure row for one file — read before removing a single
        sub-document to know which figure-crop blobs to clean up."""
        ...


class EntityStore(Protocol):
    """Contract for `entities`/`entity_relations`/`chunk_entities` — the
    lightweight, document-scoped knowledge graph extracted per document
    (`ingestion.entities`), and its retrieval channel (ADR 0017)."""

    async def replace_for_document(
        self,
        document_id: str,
        entities: Sequence[Entity],
        relations: Sequence[EntityRelation],
        chunk_entities: Sequence[ChunkEntity] = (),
    ) -> None: ...

    async def replace_for_document_file(
        self,
        document_file_id: str,
        entities: Sequence[Entity],
        relations: Sequence[EntityRelation],
        chunk_entities: Sequence[ChunkEntity] = (),
    ) -> None: ...

    async def get_graph_for_document(
        self, document_id: str
    ) -> tuple[Sequence[Entity], Sequence[EntityRelation]]: ...

    async def graph_search(
        self,
        *,
        embedding: list[float] | None,
        entity_limit: int = 10,
        hops: int = 1,
        chunk_limit: int = 20,
        cross_document: bool = True,
        fuzzy: bool = False,
        fuzzy_threshold: float = 0.85,
        collection_id: str | None = None,
        principal_ids: Sequence[tuple[str, str]] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Graph-expanded retrieval: rank entities by embedding similarity to
        the query, expand `hops` over `entity_relations` to their neighbours,
        and return the chunks those entities were extracted from (via
        `chunk_entities`), ACL-scoped by the owning document. `cross_document`
        additionally bridges entities that share a normalized `(name, type)`
        across documents; `fuzzy` widens that bridge to embedding-similar
        entities (spelling/format variants) above `fuzzy_threshold` — so an
        expansion chain can span uploads (ADR 0017). `document_ids`, when
        given, restricts both the seed entities and the final chunks to those
        documents — re-checked after hop expansion since a cross-document hop
        can otherwise reach a document outside the filter, same reasoning as
        the ACL re-check. `None` embedding (or no entity match) returns `[]`
        — never raises."""
        ...

    async def update_entity_description(
        self, entity_id: str, description: str | None
    ) -> Entity | None:
        """Admin-driven correction to one entity's description (`PATCH
        /admin/entities/{id}`). Immediate, but not durable across a
        re-ingestion of the entity's document — the next sync re-extracts and
        overwrites it, same caveat as editing a chunk (ADR 0019). Returns the
        updated row, or `None` if `entity_id` doesn't exist."""
        ...

    async def list_aliases(self) -> Sequence[EntityAlias]:
        """Every admin-curated naming correction (`/admin` entity-aliases
        list), newest first."""
        ...

    async def create_alias(
        self, *, alias_name: str, alias_type: str, canonical_name: str, canonical_type: str
    ) -> EntityAlias:
        """Records a naming correction (`POST /admin/entity-aliases`). Does
        not itself touch any already-persisted `Entity` row — pair with
        `rename_entities` to apply it retroactively."""
        ...

    async def delete_alias(self, alias_id: str) -> None:
        """Removes a naming correction. Does not un-rename entities already
        merged under it — same no-destructive-undo shape as the rest of
        `/admin`."""
        ...

    async def alias_map(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], tuple[str, str]]:
        """For each `(name, type)` pair (case-insensitive) that has a matching
        alias row, the canonical `(name, type)` it resolves to; pairs with no
        alias are simply absent from the result. Consulted by
        `ingestion.sync` before a freshly extracted entity is persisted, so a
        future upload converges on the admin-corrected spelling instead of
        reintroducing the duplicate."""
        ...

    async def rename_entities(
        self, *, alias_name: str, alias_type: str, canonical_name: str, canonical_type: str
    ) -> Sequence[Entity]:
        """Bulk-renames every already-persisted `Entity` row matching
        `alias_name`/`alias_type` (case-insensitive) to the canonical
        name/type, across every document — safe because relations/
        `ChunkEntity` reference entities by id, never by name. Returns the
        renamed rows (with stale embeddings — the caller re-embeds and saves
        them via `save_entities`)."""
        ...

    async def save_entities(self, entities: Sequence[Entity]) -> None:
        """Persists in-place edits to already-loaded `Entity` rows (e.g. a
        recomputed embedding after `rename_entities`)."""
        ...

    async def search_entities(self, query: str, *, limit: int = 20) -> Sequence[Entity]:
        """Corpus-wide, case-insensitive entity search (`GET
        /admin/entities/search`) — full-text over `name || description`
        (`entities.tsv`, a GIN-indexed generated column, same `simple`-config
        convention as `Chunk.tsv`), prefix-matched per token so "postgre"
        finds "PostgreSQL". Backs the admin "merge into" picker when the
        target entity isn't in the document currently open in the knowledge-
        graph view — the `EntityStore.rename_entities`/`alias_map` machinery
        is already corpus-wide, this just lets the UI find a target outside
        the loaded document. Postgres-only (raises `NotImplementedError`
        otherwise, same as `ChunkStore.sparse_search` — no silent fallback to
        a slower/different-semantics scan)."""
        ...

    async def merge_duplicate_entities(
        self,
        name: str,
        type: str,
        *,
        combine_description: Callable[[str, str], Awaitable[str]] | None = None,
    ) -> int:
        """After `rename_entities`, two `Entity` rows in the *same* document
        can end up sharing `(name, type)` — the just-renamed row and one that
        was already canonical there. Unlike ingestion (which dedupes before
        insert), a retroactive rename only touches the row, not the document
        it lives in, so this is a separate consolidation pass: per document
        with more than one matching row, keeps the oldest, repoints its
        `chunk_entities`/`entity_relations` from the others onto it (skipping
        a `ChunkEntity` link the survivor already has, so a chunk isn't
        double-linked), and deletes the rest. Without this, a merge just
        renames rather than actually hiding the duplicate node from
        `GET /documents/{id}/knowledge-graph`. Returns how many rows were
        removed.

        If the surviving row has no description, a duplicate's description
        (if any) is simply adopted. If both have a *different* description,
        `combine_description` (when given — the caller's
        `modules.entity_merge.EntityMergeModule` call, since this package
        must not import `ai_gateway`/`modules` itself) is awaited to produce
        one combined description; a failure, or no callback given, falls
        back to keeping the surviving row's own description rather than
        silently discarding the duplicate's."""
        ...


class IngestionJobStore(Protocol):
    """Contract for `ingestion_jobs` — one row per (re)ingestion run,
    written before parse/chunk/embed work starts so a durable "running"
    state survives a mid-run crash (`ingestion.jobs`)."""

    async def create(self, job: IngestionJob) -> IngestionJob: ...

    async def finish(
        self, job_id: str, *, state: str, error: str | None = None
    ) -> IngestionJob | None: ...

    async def get(self, job_id: str) -> IngestionJob | None: ...

    async def set_trace_session_id(self, job_id: str, trace_session_id: str) -> None: ...

    async def get_latest_for_document(self, document_id: str) -> IngestionJob | None: ...

    # Backs the startup reconcile sweep (`ingestion.tasks`): a job still
    # RUNNING long past `started_before` is orphaned (its worker *and* the
    # engine died) rather than merely slow, so its file is re-queued.
    async def list_stale_running(
        self, *, started_before: datetime, limit: int
    ) -> Sequence[IngestionJob]: ...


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
    """Contract for `llm_usage`/`trace_scores` — the two things this database
    keeps of a traced interaction now that span waterfalls live in Jaeger
    instead (ADR 0021). `add_usage`/`add_scores` are the OTel exporter's write
    path. Kept separate from `SessionStore` so the exporter can append usage
    without touching session lifecycle."""

    async def add_usage(self, rows: Sequence[LlmUsage]) -> None: ...

    async def add_scores(self, scores: Sequence[TraceScore]) -> None: ...

    async def scores_for_session(self, session_id: str) -> Sequence[TraceScore]: ...

    async def aggregate_for_sessions(self, session_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """`{session_id: {"call_count": int, "total_cost_usd": float | None,
        "total_tokens": int | None}}` for each id in `session_ids`, computed
        live from `llm_usage` (`SUM`/`COUNT` grouped by `session_id`) rather
        than read off `TraceSession`'s own roll-up columns — those are left
        `None`/`0` at session-close time (`observability.otel.open_session`)
        since usage rows are still being written by fire-and-forget background
        tasks when the session ends, so they're never a reliable source.
        `total_cost_usd`/`total_tokens` are `None` (not `0`) when no row in
        the session carries a value. A session id with no model attempts is
        simply absent from the returned dict."""
        ...

    async def session_ids_for_score(
        self, *, name: str, value: str, started_after: datetime | None = None, limit: int = 5000
    ) -> list[str]:
        """Every distinct `session_id` carrying a CATEGORICAL `trace_scores`
        row named `name` with `value_str == value` (optionally only those
        created at/after `started_after`) — how `experiments.service` finds
        the sessions an A/B variant produced (each chat turn tags its session
        with an `experiment` score `"<experiment_id>:<variant_key>"`), and how
        `experiments.canary` scopes a candidate variant's recent health."""
        ...

    async def aggregate_scores_for_sessions(
        self, session_ids: Sequence[str]
    ) -> dict[str, dict[str, float]]:
        """`{score_name: {"count": int, "mean": float}}` over every NUMERIC
        `trace_scores` row belonging to any session in `session_ids` — the
        per-variant quality aggregate `experiments.service.experiment_results`
        reports (e.g. mean `retrieval_confidence`/`tool_compliance` for each
        A/B arm). Empty dict when the sessions carry no numeric scores."""
        ...

    async def aggregate_scores_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, dict[str, float]]:
        """`{score_name: {"count": int, "mean": float}}` over NUMERIC
        `trace_scores` created in `[started_after, started_before)` — the
        window aggregate `observability.drift` compares recent-vs-baseline."""
        ...

    async def latency_stats_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, float]:
        """`{"count": int, "error_rate": float, "avg_duration_ms": float,
        "p95_duration_ms": float}` over `llm_usage` rows started in
        `[started_after, started_before)` — the latency/error drift signals.
        Zeros when the range has no model attempts."""
        ...

    async def latency_stats_for_sessions(self, session_ids: Sequence[str]) -> dict[str, float]:
        """Same shape as `latency_stats_for_range`, but over the `llm_usage`
        rows of the given sessions — `experiments.canary`'s per-variant health
        signals. Zeros for an empty/usage-less set."""
        ...

    async def aggregate_tokens_for_range(
        self, *, started_after: datetime, started_before: datetime
    ) -> dict[str, Any]:
        """Aggregates `llm_usage` rows started in
        `[started_after, started_before)`, both overall and broken down per
        `"provider:model"` —
        `observability.daily_stats`'s source query for one UTC day. Returns
        `{"total_input_tokens": int, "total_output_tokens": int,
        "total_cost_usd": float, "models": [{"model_id": str,
        "provider": str | None, "input_tokens": int, "output_tokens": int,
        "cost_usd": float, "success_calls": int, "error_calls": int}, ...]}`
        — zeros/empty list when no row in range carries a `model_id`.
        `success_calls`/`error_calls` count rows by `LlmUsage.outcome`
        (`"success"` vs. anything else — `"failure"`/`"skipped_circuit_open"`);
        a row with no `outcome` set counts toward neither."""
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
    dashboard. Same incremental-sync shape as `ToolCatalogStore`, minus the vector column."""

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


class RetrievalEvalCatalogStore(Protocol):
    """Contract for admin-imported retrieval-eval datasets (`POST /admin/
    retrieval-datasets/import`). Unlike `EvalCatalogStore` there's no
    content-hash sync path — these datasets are only ever imported, never
    code-synced — so there's no `upsert_suite`, just `create_suite` and the
    read methods backing the dashboard."""

    async def create_suite(
        self, suite: RetrievalEvalSuite, cases: Sequence[RetrievalEvalCaseRow]
    ) -> None:
        """Insert a brand-new, admin-named dataset. The caller (`api.admin`) is
        responsible for rejecting a name collision before calling this."""
        ...

    async def delete_suite(self, suite_id: str) -> bool:
        """Delete a dataset and its cases. Returns False if `suite_id` didn't
        exist."""
        ...

    async def list_suites(self) -> Sequence[RetrievalEvalSuite]: ...

    async def get_suite(self, suite_id: str) -> RetrievalEvalSuite | None: ...

    async def cases_for_suite(self, suite_id: str) -> Sequence[RetrievalEvalCaseRow]: ...


class RetrievalEvalRunStore(Protocol):
    """Contract for admin-triggered retrieval-eval runs (`POST /admin/
    retrieval-evals/runs`). `create_run` records the config snapshot; the task
    streams `add_result` per case; `finish_run` denormalizes the aggregate IR
    metrics. Same idempotent-`add_result` and LEFT-JOIN suite-name shape as
    `EvalRunStore`, minus the case-first views the retrieval UI doesn't need."""

    async def create_run(self, run: RetrievalEvalRun) -> RetrievalEvalRun: ...

    async def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        aggregate: dict[str, float],
        scored_count: int,
        skipped_count: int,
        total_count: int,
        ended_at: datetime,
    ) -> None: ...

    # Idempotent on (result.run_id, result.case_id) — upserts in place, so a
    # redelivered/retried run task is safe.
    async def add_result(self, result: RetrievalEvalCaseResult) -> None: ...

    async def list_runs(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[RetrievalEvalRun], bool]: ...

    async def get_run(self, run_id: str) -> RetrievalEvalRun | None: ...

    async def list_runs_with_suite_name(
        self, *, suite_id: str | None = None, limit: int, offset: int
    ) -> tuple[Sequence[tuple[RetrievalEvalRun, str | None]], bool, int]: ...

    async def get_run_with_suite_name(
        self, run_id: str
    ) -> tuple[RetrievalEvalRun, str | None] | None: ...

    async def results_for_run(self, run_id: str) -> Sequence[RetrievalEvalCaseResult]: ...

    async def stale_running_runs(self, older_than: datetime) -> Sequence[RetrievalEvalRun]:
        """RUNNING runs whose `started_at` is older than `older_than` — the
        reconcile sweep's input (a run whose single task died before finishing)."""
        ...


class ExperimentStore(Protocol):
    """Contract for A/B tests and canary rollouts (`experiments.*`). CRUD on
    the `Experiment` row plus the sticky per-unit `ExperimentAssignment`.
    `list_running` is the hot-path read the chat context seam calls on every
    turn (`experiments.service.active_experiment`) — kept narrow (only
    `RUNNING` rows) so that read stays cheap. `record_assignment` is
    idempotent on `(experiment_id, unit_id)` so the same unit hitting the seam
    twice concurrently can't create two assignment rows."""

    async def create(self, experiment: Experiment) -> Experiment: ...

    async def get(self, experiment_id: str) -> Experiment | None: ...

    async def get_by_name(self, name: str) -> Experiment | None: ...

    async def list_experiments(
        self, *, status: ExperimentStatus | None = None, limit: int, offset: int
    ) -> tuple[Sequence[Experiment], bool, int]: ...

    async def list_running(self) -> Sequence[Experiment]: ...

    async def set_status(
        self, experiment_id: str, status: ExperimentStatus, *, decided: bool = False
    ) -> Experiment | None:
        """Transition an experiment's lifecycle state. `decided=True` stamps
        `decided_at` (the canary health check's terminal promote/rollback, or
        a manual A/B stop) so the results view can show when a verdict was
        reached."""
        ...

    async def record_assignment(
        self, *, experiment_id: str, unit_id: str, variant_key: str, session_id: str | None
    ) -> ExperimentAssignment:
        """Persist (or return the existing) sticky assignment for one unit.
        Idempotent on `(experiment_id, unit_id)`."""
        ...

    async def assignment_counts(self, experiment_id: str) -> dict[str, int]:
        """`variant_key -> assigned unit count` for one experiment — the
        exposure denominator the results view reports alongside per-variant
        quality/cost aggregates."""
        ...

    async def session_ids_by_variant(self, experiment_id: str) -> dict[str, list[str]]:
        """`variant_key -> [session_id, ...]` for every assignment of one
        experiment that recorded a session — the join key the results view
        uses to pull each variant's trace aggregates from `trace_spans`/
        `trace_scores`."""
        ...


class TrainingExampleStore(Protocol):
    """Contract for the curated training corpus (`feedback.*`, `finetune.*`).
    `upsert` is idempotent on `dedupe_key` so re-harvesting is safe. `list_*`
    backs the `/admin/training-data` review queue; `set_status` is the
    approve/reject action; `approved_for_export` is the fine-tune builder's
    read (only `APPROVED`, positive-polarity rows)."""

    async def upsert(self, example: TrainingExample) -> TrainingExample: ...

    async def get(self, example_id: str) -> TrainingExample | None: ...

    async def list_examples(
        self,
        *,
        status: TrainingExampleStatus | None = None,
        source: str | None = None,
        limit: int,
        offset: int,
    ) -> tuple[Sequence[TrainingExample], bool, int]: ...

    async def set_status(
        self, example_id: str, status: TrainingExampleStatus, *, reviewed_by: int | None = None
    ) -> TrainingExample | None: ...

    async def approved_for_export(self) -> Sequence[TrainingExample]:
        """Every `APPROVED` example eligible for a fine-tune training file —
        the builder (`finetune.export`) filters these to positive polarity."""
        ...

    async def mark_exported(self, example_ids: Sequence[str]) -> None:
        """Flip the given rows to `EXPORTED` after a fine-tune file is built,
        so they aren't silently reused without an explicit re-approval."""
        ...

    async def counts_by_status(self) -> dict[str, int]: ...


class FineTuneJobStore(Protocol):
    """Contract for fine-tuning jobs (`finetune.jobs`). `create` writes the
    `PENDING` row before any work; `update` advances the lifecycle/metrics as
    the (simulated) training progresses; `list_jobs`/`get` back
    `/admin/finetune`."""

    async def create(self, job: FineTuneJob) -> FineTuneJob: ...

    async def get(self, job_id: str) -> FineTuneJob | None: ...

    async def update(
        self,
        job_id: str,
        *,
        status: FineTuneJobStatus | None = None,
        dataset_size: int | None = None,
        training_file_key: str | None = None,
        result_model_id: str | None = None,
        metrics: dict | None = None,
        error: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
    ) -> FineTuneJob | None: ...

    async def list_jobs(
        self, *, limit: int, offset: int
    ) -> tuple[Sequence[FineTuneJob], bool, int]: ...


class DriftReportStore(Protocol):
    """Contract for `drift_reports` — one snapshot per UTC day, computed by
    `observability.drift` (same self-scheduled two-phase-claim shape as
    `daily_stats`). `upsert` idempotent on `date`; `list_recent`/`get` back
    `/admin/drift`."""

    async def upsert(self, report: DriftReport) -> None: ...

    async def get(self, day: str) -> DriftReport | None: ...

    async def list_recent(self, *, limit: int) -> Sequence[DriftReport]: ...


@dataclass(frozen=True, slots=True)
class IngestionStores:
    """The stores one ingestion run needs, bundled because they must share
    a single session: the pipeline writes chunks/figures/entities and then
    rolls the container `Document.status` up from its files, so splitting them
    across sessions would let a status recompute read a sibling file's
    half-committed state. Handed out by
    `storages.providers.get_ingestion_stores` — the Hatchet ingest task has no
    request-scoped session to hang `Depends` off of."""

    document_store: DocumentStore
    document_file_store: DocumentFileStore
    chunk_store: ChunkStore
    figure_store: FigureStore
    entity_store: EntityStore
    ingestion_job_store: IngestionJobStore
    chunk_artifact_store: ChunkArtifactStore
