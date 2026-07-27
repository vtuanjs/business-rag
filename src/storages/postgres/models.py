"""Persisted tables. SQLModel classes double as the Pydantic schema that
would otherwise be hand-written for these, per the "everything crossing a
boundary is a typed model" style rule.
"""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy import JSON, Column, Index, String, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlmodel import Field, SQLModel

from pkg.utils import naive_utcnow, uuid7


class UserType(StrEnum):
    """Account role. `ADMIN` unlocks the `/admin` surface
    (`api.admin`, gated by `auth.get_current_admin`); everyone else
    is a plain `USER`. New registrations default to `USER` — an admin is
    seeded, not self-promoted (see `db/seed/`)."""

    USER = "USER"
    ADMIN = "ADMIN"


# all-MiniLM-L6-v2's output dimension (ai_gateway.embeddings' default
# embedding model) — pgvector's `vector` column type is fixed-dimension, so
# this must match whatever model Settings.embedding_model resolves to.
# Used by the tool/criteria catalogs (AiTool*/SemanticCacheEntry), NOT by
# RAG document/figure chunks — see RAG_EMBEDDING_DIM below for those.
EMBEDDING_DIM = 384

# `SemanticCacheEntry.embedding`'s column type: a pgvector `vector(EMBEDDING_DIM)`
# on Postgres — enabling `PostgresSemanticCacheStore.find_similar` to run its
# cosine-distance comparison in SQL instead of pulling rows into Python —
# falling back to plain JSON on any other dialect. `with_variant` (not a
# `TypeDecorator`) is required here: pgvector's `cosine_distance`/etc. are
# defined on `Vector`'s comparator, and only `with_variant` preserves a
# type's own comparator for query construction while swapping the
# dialect-level column type — a `TypeDecorator` would use its own generic
# comparator instead and lose `cosine_distance`. SQLite (the in-memory
# engine `tests/conftest.py` uses for every Postgres-backed test per this
# project's testing rule) has no pgvector extension, so tests exercise the
# JSON fallback path instead.
EmbeddingType = Vector(EMBEDDING_DIM).with_variant(JSON(), "sqlite")

# nomic-ai/nomic-embed-text-v1.5's output dimension (RagSettings.
# rag_embedding_model, ai_gateway.embeddings) — the RAG document/figure
# chunk embedding model, deliberately a separate dimension/column type from
# EMBEDDING_DIM above (the tool/criteria catalogs' 384-dim all-MiniLM-L6-v2
# embeddings): a larger long-context model suits document retrieval better,
# and the two embedding spaces are never compared against each other.
RAG_EMBEDDING_DIM = 1024

# `Chunk.embedding`/`Figure.embedding`'s column type: `halfvec` (half-
# precision) rather than `vector` — roughly half the storage of `Vector` for
# a negligible recall cost at this dimension, worthwhile given the volume of
# chunks a real document corpus produces. Same `with_variant`-not-
# `TypeDecorator` requirement as `EmbeddingType` above (preserves pgvector's
# comparator for `.cosine_distance()`).
RagEmbeddingType = HALFVEC(RAG_EMBEDDING_DIM).with_variant(JSON(), "sqlite")

# `AiTool.tool_metadata`'s column type: JSONB on Postgres (so a GIN index can
# accelerate the tenant/grade/role `WHERE` filters the 2-layer tool router
# will eventually push down — see `AiTool`), falling back to plain JSON on
# any other dialect (the in-memory SQLite test engine). Base type is JSON so
# SQLite keeps working; `with_variant` swaps in JSONB only on Postgres.
MetadataType = JSON().with_variant(postgresql.JSONB(), "postgresql")


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    password: str
    is_active: bool = True
    # Stored as a plain string column (not a native Postgres enum): keeps the
    # in-memory SQLite test engine happy and lets the role vocabulary grow
    # without an enum-type migration; pydantic re-validates it into UserType.
    type: UserType = Field(
        default=UserType.USER,
        sa_column=Column(String, nullable=False, server_default=UserType.USER.value),
    )
    created_at: datetime = Field(default_factory=naive_utcnow)


class ChatThreadOwner(SQLModel, table=True):
    """Maps a LangGraph chat `thread_id` to the user who started it, so
    `/tutor/chat/*` can scope listing/reading to the caller — the
    checkpointer itself has no notion of ownership. The sidebar's ordering
    is a real `ORDER BY pinned_at DESC NULLS LAST, created_at DESC
    LIMIT/OFFSET` SQL query (`PostgresChatThreadStore.list_owners_for_user`)
    rather than sorting in application code: pinned threads (`pinned_at` set
    via `set_pinned`) float to the top, most-recently-pinned first, then
    everything else newest-created first."""

    __tablename__ = "chat_thread_owners"

    thread_id: str = Field(primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    created_at: datetime = Field(default_factory=naive_utcnow, index=True)
    pinned_at: datetime | None = Field(default=None, index=True)
    custom_title: str | None = Field(default=None)


class FeedbackRating(StrEnum):
    """Thumbs up/down on one assistant message — the capture side of the
    "feedback loops" LLMOps item. `feedback.harvest` folds these into the
    `TrainingExample` corpus (ADR 0015); `observability.drift` counts them as
    a quality signal (ADR 0016)."""

    UP = "UP"
    DOWN = "DOWN"


class ChatMessageFeedback(SQLModel, table=True):
    """One user's thumbs rating on one message of one thread. There is no
    per-message id anywhere in this repo — individual messages live opaquely
    inside LangGraph's own Postgres checkpointer (the `checkpoints` table,
    not owned by this file) — so a message is identified the same way a
    client already does when paging `GET /chat/threads/{id}`: its 0-based
    position (`message_index`) in that thread's chronological message list.
    Unique on `(thread_id, message_index, created_by)` so a resubmitted
    rating updates the existing row in place (`PostgresChatFeedbackStore.
    upsert_feedback`) instead of accumulating duplicates per user per
    message."""

    __tablename__ = "chat_message_feedback"
    __table_args__ = (
        UniqueConstraint(
            "thread_id", "message_index", "created_by", name="uq_chat_message_feedback_message_user"
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    thread_id: str = Field(foreign_key="chat_thread_owners.thread_id", index=True)
    message_index: int
    rating: FeedbackRating = Field(sa_column=Column(String, nullable=False))
    comment: str | None = Field(default=None)
    created_by: int = Field(foreign_key="users.id", index=True)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class RefreshToken(SQLModel, table=True):
    """Tracks the currently-valid refresh token issued to a user. The token
    itself is a signed JWT (verified without a DB lookup); this row only
    tracks its `jti` so a presented token can be checked for revocation and
    rotated in place on `/auth/refresh` — one live row per issuance, not an
    audit trail of every past token."""

    __tablename__ = "refresh_tokens"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    jti: str = Field(index=True)
    expires_at: datetime
    revoked_at: datetime | None = None
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class UploadedFile(SQLModel, table=True):
    """Ownership metadata for a blob in the `ObjectStore` (RustFS today).
    The bytes themselves never touch Postgres — only who uploaded which
    object key, so `GET /files/{key}` can scope access to the
    uploader."""

    __tablename__ = "uploaded_files"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    object_key: str = Field(unique=True, index=True)
    content_type: str
    size_bytes: int
    created_at: datetime = Field(default_factory=naive_utcnow)


class SemanticCacheEntry(SQLModel, table=True):
    """Backend row for `ai_gateway.cache.SemanticCache` — a generic
    embedding-similarity reply cache. `namespace` is the output schema's
    class name, scoping lookups so different structured-output types sharing
    this table never collide. `source_ref` is an opaque, optional
    caller-supplied id with no meaning to this table itself —
    `PostgresSemanticCacheStore.delete_by_ref` lets a caller invalidate
    every cache row tied to that ref."""

    __tablename__ = "semantic_cache_entries"

    id: str = Field(default_factory=uuid7, primary_key=True)
    namespace: str = Field(index=True)
    payload: dict = Field(sa_column=Column(JSON, nullable=False))
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(EmbeddingType, nullable=True)
    )
    # The turn-scoped question this entry was embedded/matched against (see
    # `pkg.utils.current_turn_question`) — stored so a cache hit can tell the
    # caller *which* prior question it's reusing an answer for, and so
    # `/admin`'s Semantic Cache browser doesn't have to decode `payload` to
    # show what was asked.
    question: str | None = Field(default=None)
    source_ref: str | None = Field(default=None, index=True)
    created_at: datetime = Field(default_factory=naive_utcnow, index=True)


class AiTool(SQLModel, table=True):
    """Layer-2 tool catalog for the 2-layer routing architecture: the
    discovery metadata of every model-invokable raw tool, one row per tool,
    so tool *selection* can be a `domain_id`-filtered, embedding-ranked SQL
    query instead of binding every tool's schema into the prompt. Only
    *routing* metadata lives here — `schema_json` (the function-calling arg
    schema, for reference/debugging), `description` (what the tool is for),
    `domain_id` (the `ToolDomain` slug the Layer-1 router classifies into).
    Ranking is done over `AiToolExemplar`, not a parent-row embedding, so this
    table carries no embedding column. Execution never touches this table: a
    retrieved `name` is resolved back to the actual in-code `@tool` callable
    via `tools.TOOL_REGISTRY`, since a Python callable can't be
    persisted — the catalog is a discovery index over the code, kept in sync
    by `tools.catalog.sync_tool_catalog` (`just sync-tools`).

    `tool_metadata` (JSONB on Postgres) is reserved for the deferred
    multi-tenant ACL layer — tenant/grade/role properties the retriever will
    filter on at the SQL `WHERE` before ranking (spec §4); empty `{}` today,
    so no filtering happens yet. `domain_id`/`name` are plain string columns
    (not native enums) for the same SQLite-friendliness reason as
    `User.type`; `name` is unique — it *is* the registry key.

    `enabled` is a separate, admin-owned on/off switch (`PATCH
    /admin/tools/{name}`) — a deploy kill-switch for a tool that's flaky or
    not yet safe in production, independent of the deferred ACL layer above.
    `Layer2CatalogStore.retrieve` filters it out at the SQL `WHERE`.
    `sync_tool_catalog` never writes this field, so a re-sync can't silently
    re-enable a tool an admin turned off."""

    __tablename__ = "ai_tools"
    # GIN over `tool_metadata` (JSONB) for the deferred ACL filter. Declared
    # here so SQLModel.metadata is the source of truth Alembic autogenerate
    # diffs against — otherwise it reflects it from the DB, finds no match, and
    # proposes dropping it on every run. `postgresql_*` kwargs are dropped on
    # the SQLite test dialect, degrading to a plain (harmless) index.
    __table_args__ = (Index("ix_ai_tools_metadata", "tool_metadata", postgresql_using="gin"),)

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(unique=True, index=True)
    domain_id: str = Field(index=True)
    description: str
    # DB column is `schema_json`; the Python attribute is `tool_schema` to
    # avoid shadowing SQLModel/pydantic's own deprecated `schema_json` method.
    tool_schema: dict = Field(sa_column=Column("schema_json", JSON, nullable=False))
    tool_metadata: dict = Field(
        default_factory=dict, sa_column=Column("tool_metadata", MetadataType, nullable=False)
    )
    # Content hash of everything last synced+embedded for this tool (see
    # `tools.catalog.tool_content_hash`). `sync_tool_catalog` skips
    # re-embedding this tool when it equals the current in-code hash, so an
    # unchanged deploy does no embedding work — independently of its sibling
    # tools and its domain. Default "" so a brand-new row never matches a real
    # hash and gets its first sync.
    content_hash: str = Field(default="")
    enabled: bool = Field(default=True, index=True)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class AiToolDomain(SQLModel, table=True):
    """Layer-1 domain catalog for the 2-layer routing architecture: one row
    per `ToolDomain` (the routing taxonomy — "math", "physics", ...), each
    with a `description` (the same text `tools.
    TOOL_DOMAIN_DESCRIPTIONS` uses), so classifying a query into a domain can
    start as an `id IN (...)`-filtered, embedding-ranked SQL query over
    `AiToolDomainExemplar` — narrowing to a handful of candidates — before
    `modules.router.RouterModule` (an LLM call) confirms one of them.
    Unlike `AiTool`, there's no `schema_json`/`tool_metadata`: a domain isn't a
    callable tool, just a taxonomy entry whose exemplars are embed-searched
    over. Kept in sync by `tools.catalog.sync_tool_catalog` (`just
    sync-tools`), same as `AiTool`."""

    __tablename__ = "ai_tool_domains"

    # The `ToolDomain` slug ("math", "physics", ...) is the natural primary key —
    # no surrogate id, so the `domain_id` on `AiTool`/`AiToolExemplar`/
    # `AiToolDomainExemplar` references this `id` directly.
    id: str = Field(primary_key=True)
    description: str
    # Content hash of this domain's domain-level content last synced+embedded —
    # its description + domain exemplars only, NOT its tools (each `AiTool`
    # carries its own `content_hash` and is skipped independently). See
    # `tools.catalog.domain_content_hash`. `sync_tool_catalog` skips
    # re-embedding this domain's exemplars when it equals the current in-code
    # hash, so an unchanged deploy does no embedding work. Default "" so a
    # brand-new row never matches a real hash and gets its first sync.
    catalog_hash: str = Field(default="")
    # Admin-owned kill-switch (`PATCH /admin/tool-domains/{domain_id}`), same
    # shape as `AiTool.enabled` — disabling a domain removes it from Layer 1a
    # candidates entirely, so every query in that domain falls through to
    # search_documents. Never written by `sync_tool_catalog`.
    enabled: bool = Field(default=True, index=True)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class AiToolDomainExemplar(SQLModel, table=True):
    """Layer-1a retrieval index: concrete example queries for a `ToolDomain`,
    many rows per domain, each embedded on its own. Exists because a short/
    low-signal query (e.g. "2313 x 3333 = ?") matches a *description* vector
    ("math: solve equations, ...") only at noise level — query↔query
    similarity is far stronger than query↔abstract-description — so a domain
    is ranked by the MAX similarity across its exemplars — the domain has no
    single description-level embedding of its own. Kept separate from
    `AiTool*Exemplar` (rather than deriving domain rank from tool exemplars) so
    a domain's identity is embedded once, as a small curated set representing
    the domain's breadth, independent of how many tools it holds — the set
    doesn't grow with tool count. Populated by
    `tools.catalog.sync_tool_catalog` (`just sync-tools`); `embedding`
    nullable and skipped-if-null on retrieve, same best-effort rule as
    `PostgresSemanticCacheStore`."""

    __tablename__ = "ai_tool_domain_exemplars"
    # pgvector HNSW over `embedding` (cosine) for Layer-1a exemplar retrieval —
    # see AiTool.__table_args__ for why it's declared on the model.
    __table_args__ = (
        Index(
            "ix_ai_tool_domain_exemplars_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    domain_id: str = Field(index=True)
    exemplar_text: str
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(EmbeddingType, nullable=True)
    )
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class AiToolExemplar(SQLModel, table=True):
    """Layer-2 retrieval index: concrete example queries for a single raw
    tool, many rows per tool, each embedded on its own — the tool-level
    counterpart of `AiToolDomainExemplar`, for the same query↔exemplar-beats-
    query↔description reason. A tool is ranked within its confirmed domain by
    the MAX similarity across its exemplars — the tool has no single
    description-level embedding of its own. `domain_id` is denormalized from
    the tool's `AiTool.domain_id` so Layer 2 can filter to one domain without
    joining `ai_tools`. Populated by
    `tools.catalog.sync_tool_catalog`; `embedding` nullable and
    skipped-if-null on retrieve, same best-effort rule as
    `PostgresSemanticCacheStore`."""

    __tablename__ = "ai_tool_exemplars"
    # pgvector HNSW over `embedding` (cosine) for Layer-2 exemplar retrieval —
    # see AiTool.__table_args__ for why it's declared on the model.
    __table_args__ = (
        Index(
            "ix_ai_tool_exemplars_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    tool_name: str = Field(index=True)
    domain_id: str = Field(index=True)
    exemplar_text: str
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(EmbeddingType, nullable=True)
    )
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class DocumentStatus(StrEnum):
    """Ingestion lifecycle of a `Document` row (`ingestion.sync`)."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class Document(SQLModel, table=True):
    """One knowledge-base entry — a *container* of one or more uploaded files
    (`DocumentFile`), each parsed/chunked/embedded independently. This is the
    unit the rest of the system treats as "a document": ACL, retrieval scope
    (chunks/figures carry this row's `document_id`), citations, and the
    knowledge-graph view are all document-level. `collection_id` is a
    free-form caller-chosen grouping (e.g. a department/workspace), optionally
    scoping retrieval; `meta` is a free-form JSON bag for source-specific
    detail.

    `source_uri`/`content_hash`/`page_count` are vestigial here — they moved
    to `DocumentFile` (the per-file identity/dedup anchors) once a document
    could hold more than one file, and are left nullable on the container only
    to avoid a wider migration. `status` is an *aggregate* rolled up from the
    document's files (`ingestion.status.aggregate_document_status`)."""

    __tablename__ = "documents"

    id: str = Field(default_factory=uuid7, primary_key=True)
    collection_id: str | None = Field(default=None, index=True)
    # Vestigial (see class docstring): the real per-file upload path lives on
    # `DocumentFile.source_uri`. Nullable + non-unique on the container.
    source_uri: str | None = Field(default=None, index=True)
    title: str | None = Field(default=None)
    mime: str | None = Field(default=None)
    content_hash: str = Field(default="", index=True)
    status: DocumentStatus = Field(
        default=DocumentStatus.PENDING,
        sa_column=Column(
            String, nullable=False, index=True, server_default=DocumentStatus.PENDING.value
        ),
    )
    page_count: int | None = Field(default=None)
    meta: dict = Field(default_factory=dict, sa_column=Column("meta", MetadataType, nullable=False))
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class DocumentFile(SQLModel, table=True):
    """One uploaded file (sub-document) within a `Document` container. This is
    the ingestion unit: `source_uri` is the `/files/<key>` upload path (never
    raw bytes — ADR 0005's pattern), unique so re-ingesting the same upload
    updates this row rather than duplicating it; `content_hash` (sha256 over
    the parsed markdown, not raw bytes) is what `ingestion.sync` compares to
    skip re-embedding an unchanged file. Each file's chunks/figures/entities
    carry both `document_id` (retrieval/ACL scope, shared with sibling files)
    and this row's id via `document_file_id` (provenance, so a single file can
    be removed without touching its siblings).

    `valid_from` is the caller-asserted *as-of* date of the content — when the
    facts in it became true — deliberately distinct from `created_at` (when it
    happened to be uploaded), since a policy uploaded today may well be last
    year's. It is prefixed onto every chunk's `context_header`
    (`ingestion.enrich`), which puts it in the *embedded* text and the
    reranker's input, and surfaced next to each passage the model sees, so
    "when was this true" is answerable from retrieval rather than guessed.

    `superseded_by_id` points at the `DocumentFile` that replaced this one.
    A superseded file is excluded from retrieval (`_not_superseded_filter`)
    but its rows are retained, so an old citation stays resolvable and the
    replacement history is auditable — the durable alternative to deleting
    the old file on every correction."""

    __tablename__ = "document_files"

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    source_uri: str = Field(unique=True, index=True)
    title: str | None = Field(default=None)
    filename: str | None = Field(default=None)
    mime: str | None = Field(default=None)
    content_hash: str = Field(default="", index=True)
    valid_from: date | None = Field(default=None, index=True)
    superseded_by_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    status: DocumentStatus = Field(
        default=DocumentStatus.PENDING,
        sa_column=Column(
            String, nullable=False, index=True, server_default=DocumentStatus.PENDING.value
        ),
    )
    page_count: int | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class Chunk(SQLModel, table=True):
    """One retrieval unit within a `Document` (`ingestion.chunk`). `text` is
    the clean chunk text shown to the user/judge; `context_header` (from
    `ingestion.enrich`'s contextual-retrieval pass) is prepended only to the
    *embedded* text, kept in its own column so the UI can show clean text.
    `tsv` is a Postgres generated `tsvector` column (declared via
    `sa.Computed(...)` in the Alembic migration, not here — SQLModel has no
    portable way to express a generated column, so this field is
    `server_default`d instead of written by the ORM) backing full-text
    search (`retrieval.sparse`), spanning `context_header || expansion ||
    text`; `embedding` backs dense search (`retrieval.dense`), over the same
    three concatenated (`ingestion.sync`). `expansion` is the Doc2Query text
    (see its field comment). `figure_key` links to the nearest `Figure` by page
    proximity, when one exists on the same page."""

    __tablename__ = "chunks"
    __table_args__ = (
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    ordinal: int
    text: str
    context_header: str | None = Field(default=None)
    # Document-expansion (Doc2Query) text from `ingestion.expand`: predicted
    # user questions + synonyms. Concatenated into the *embedded* text and the
    # `tsv` generated column (`context_header || expansion || text`), so it
    # widens both dense and full-text recall — but deliberately excluded from
    # the reranker input and the text shown to the user/judge (those see only
    # `context_header + text`), so synthetic queries never distort scoring or
    # display. Nullable/best-effort: a skipped or failed expansion is `None`.
    expansion: str | None = Field(default=None)
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(RagEmbeddingType, nullable=True)
    )
    page_no: int | None = Field(default=None)
    section_path: str | None = Field(default=None)
    figure_key: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)


class ChunkArtifactKind(StrEnum):
    """Which of ingestion's per-unit LLM passes a `ChunkArtifact` row caches.
    One kind per pass that costs a model call and whose output is a pure
    function of its input text plus its prompt."""

    CONTEXT = "CONTEXT"
    EXPANSION = "EXPANSION"
    ENTITIES = "ENTITIES"
    CAPTION = "CAPTION"


class ChunkArtifact(SQLModel, table=True):
    """Content-addressed cache of ingestion's per-chunk/per-figure LLM output
    (ADR 0023), so re-ingesting a corrected document only pays for the parts
    that actually changed. Without it, editing one paragraph re-runs
    `enrich` + `expand` + `entities` for *every* chunk in the file — three
    model calls per chunk — because `DocumentFile.content_hash` is all-or-
    nothing over the whole parsed markdown.

    `cache_key` is the entire identity: a sha256 folding the kind, the
    prompt's own hash, the pass's config salt, the document title (all three
    text passes put it in the prompt), and the chunk text (or the figure
    PNG's bytes hash, for `CAPTION`). Editing a prompt file or a chunk's text
    therefore misses rather than serving a stale artifact. Deliberately *not*
    keyed on the model id: a chain has fallbacks, so which member answered
    isn't deterministic between runs, and keying on it would mean a cache
    that only ever hits when the primary provider was up both times.

    Corpus-wide rather than scoped to a document or file — identical
    boilerplate (a shared cover page, a repeated legal footer) is extracted
    once no matter how many documents carry it. `payload` holds that pass's
    raw output, in the shape the pass itself re-reads (`ingestion.artifacts`
    owns both directions).

    A cache row is written only for a *successful* call. The best-effort
    passes (`enrich`/`expand`/`entities`/`figures`) all degrade to `None` on
    failure, and caching that would freeze a transient provider outage into
    the corpus permanently."""

    __tablename__ = "chunk_artifacts"
    __table_args__ = (UniqueConstraint("cache_key", name="uq_chunk_artifacts_cache_key"),)

    id: str = Field(default_factory=uuid7, primary_key=True)
    # No `index=True`: the unique constraint below already provides the index
    # every lookup uses, and a second one on the same column would only be
    # more to write on each insert.
    cache_key: str
    # Written but never read back — the payload shape is the caller's own.
    # Kept so the table is legible to a human staring at a page of sha256s,
    # and so age-based pruning can be scoped per pass if it's ever needed.
    kind: ChunkArtifactKind = Field(sa_column=Column(String, nullable=False))
    payload: dict = Field(sa_column=Column("payload", MetadataType, nullable=False))
    created_at: datetime = Field(default_factory=naive_utcnow)


class Figure(SQLModel, table=True):
    """A cropped+captioned image extracted from a source document
    (`ingestion.figures`). `object_key` is the `ObjectStore` key the cropped
    PNG was uploaded under (same key scheme as `uploaded_files`); `caption`
    is the vision-model-generated description, also embedded so a figure can
    be retrieved by its own relevance alongside text chunks. `bbox` is the
    page-relative crop rectangle, kept for provenance/debugging."""

    __tablename__ = "figures"
    __table_args__ = (
        Index(
            "ix_figures_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    page_no: int | None = Field(default=None)
    object_key: str = Field(unique=True, index=True)
    caption: str | None = Field(default=None)
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(RagEmbeddingType, nullable=True)
    )
    bbox: dict | None = Field(default=None, sa_column=Column("bbox", MetadataType, nullable=True))
    created_at: datetime = Field(default_factory=naive_utcnow)


class Entity(SQLModel, table=True):
    """A named entity extracted from a source document (`ingestion.
    entities`) — one node in that document's lightweight knowledge graph.
    Document-scoped: the same real-world entity mentioned in two different
    documents gets two separate rows (no cross-document resolution in v1).
    Deduped by `(document_id, name, type)` at extraction time
    (`ingestion.entities.build_entity_rows`), not enforced at the DB level.

    `embedding` (of `name` + `description`) is the graph's entry point for
    retrieval (ADR 0017): a query embedding matches nearest entities, which
    are then expanded one hop over `entity_relations` and resolved to their
    source chunks via `chunk_entities`. Same 1024-dim RAG space as `Chunk`/
    `Figure`; best-effort like the extraction itself — a null embedding just
    means this entity is unreachable by graph search, never a hard failure.

    `tsv` (not declared here — see `Chunk.tsv`'s docstring for why) is a
    generated `tsvector` column over `name || description`, GIN-indexed,
    backing `PostgresEntityStore.search_entities` — a corpus-wide, case-
    insensitive lookup admins use to find a merge target that isn't in the
    document currently open (`GET /admin/entities/search`)."""

    __tablename__ = "entities"
    __table_args__ = (
        Index(
            "ix_entities_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    name: str = Field(index=True)
    type: str = Field(index=True)
    description: str | None = Field(default=None)
    embedding: list[float] | None = Field(
        default=None, sa_column=Column(RagEmbeddingType, nullable=True)
    )
    created_at: datetime = Field(default_factory=naive_utcnow)


class EntityAlias(SQLModel, table=True):
    """Admin-curated naming correction for the knowledge graph: entities named
    `alias_name`/`alias_type` are treated as the same real-world thing as
    `canonical_name`/`canonical_type`. Global (no `document_id`) — a corpus-
    wide vocabulary decision, not a per-document one, mirroring the existing
    exact-match cross-document bridge (`PostgresEntityStore._alias_entity_ids`)
    it makes actually connect for spelling variants that bridge misses (e.g.
    "Postgres" vs "PostgreSQL"). Applied two ways: retroactively, an admin
    action renames every already-persisted `Entity` row matching `alias_name`/
    `alias_type` to the canonical spelling and re-embeds it; going forward,
    `ingestion.sync` consults this table before persisting freshly extracted
    entities, so a future upload never reintroduces the duplicate."""

    __tablename__ = "entity_aliases"
    __table_args__ = (Index("ix_entity_aliases_alias", "alias_name", "alias_type"),)

    id: str = Field(default_factory=uuid7, primary_key=True)
    alias_name: str
    alias_type: str
    canonical_name: str
    canonical_type: str
    created_at: datetime = Field(default_factory=naive_utcnow)


class ChunkEntity(SQLModel, table=True):
    """Association between a `Chunk` and an `Entity` extracted from it
    (`ingestion.entities`) — the bridge that lets graph retrieval (ADR 0017)
    turn matched/expanded entities back into retrievable chunks. Many-to-many:
    one entity is deduped across every chunk it appears in, so it links to
    each of them; one chunk yields several entities. Carries `document_id`/
    `document_file_id` so it's dropped in the same per-file scope as the
    chunks/entities it joins (`replace_for_document_file`,
    `delete_with_children`)."""

    __tablename__ = "chunk_entities"
    __table_args__ = (
        Index("ix_chunk_entities_entity", "entity_id"),
        Index("ix_chunk_entities_chunk", "chunk_id"),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    chunk_id: str = Field(foreign_key="chunks.id", index=True)
    entity_id: str = Field(foreign_key="entities.id", index=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    created_at: datetime = Field(default_factory=naive_utcnow)


class EntityRelation(SQLModel, table=True):
    """A directed relation between two `Entity` rows within the same
    document (`ingestion.entities`) — one edge in that document's knowledge
    graph."""

    __tablename__ = "entity_relations"
    __table_args__ = (
        Index("ix_entity_relations_source", "source_entity_id"),
        Index("ix_entity_relations_target", "target_entity_id"),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    source_entity_id: str = Field(foreign_key="entities.id")
    target_entity_id: str = Field(foreign_key="entities.id")
    relation: str
    description: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)


class IngestionJobState(StrEnum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


class IngestionJob(SQLModel, table=True):
    """One row per (re)ingestion run, written before parse/chunk/embed work
    starts (`ingestion.jobs`) so a durable "running" state survives a
    mid-run crash — `GET /ingestion-jobs/{id}` polls this."""

    __tablename__ = "ingestion_jobs"

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    document_file_id: str | None = Field(default=None, foreign_key="document_files.id", index=True)
    state: IngestionJobState = Field(
        default=IngestionJobState.RUNNING,
        sa_column=Column(
            String, nullable=False, index=True, server_default=IngestionJobState.RUNNING.value
        ),
    )
    error: str | None = Field(default=None)
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    finished_at: datetime | None = Field(default=None)
    # Set once `open_session(TraceSessionKind.INGESTION)` returns an id
    # (`ingestion.jobs.run_tracked_sync`) — the join key from this run to
    # its `TraceSession`, letting `GET /admin/documents/{id}/ingestion-trace`
    # resolve a document's latest run straight to its trace.
    trace_session_id: str | None = Field(default=None)


class DocumentAclPrincipalType(StrEnum):
    USER = "user"
    ROLE = "role"


AUTHENTICATED_ROLE_PRINCIPAL_ID = "authenticated"
"""Sentinel `principal_id` for a `principal_type=ROLE` grant meaning "every
authenticated user". `ingestion.jobs.ensure_document_container` grants this
role on every newly created `Document` by default, and every caller that
scopes `principal_ids` (`tools.documents.search`) always includes this role
tuple — so the shared-knowledge-base default (every document visible to every
signed-in user) keeps working without requiring a per-user grant on every
document. An admin revokes this one row (`DELETE /admin/documents/{id}/
acl/{acl_id}`) and grants specific `USER` principals instead to actually
restrict a document."""


class DocumentAcl(SQLModel, table=True):
    """Grants one principal (a user or a role) access to a `Document`. A
    document with zero rows here is only reachable by callers that pass
    `principal_ids=None` to `ChunkStore.dense_search`/`sparse_search`
    (internal/unscoped callers) — any caller that passes a `principal_ids`
    list, even `[]`, fails closed against a document with no matching row.
    Indexed both directions: `(principal_type, principal_id, document_id)`
    for "what can this principal see", `document_id` alone for "who can see
    this document" (e.g. when revoking)."""

    __tablename__ = "document_acl"
    __table_args__ = (
        Index(
            "ix_document_acl_principal",
            "principal_type",
            "principal_id",
            "document_id",
        ),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", index=True)
    principal_type: DocumentAclPrincipalType = Field(sa_column=Column(String, nullable=False))
    principal_id: str
    created_at: datetime = Field(default_factory=naive_utcnow)


class TraceSessionKind(StrEnum):
    """What produced a trace session — a live chat request (one per graph
    invocation) or an admin-triggered eval run. Grouping every span/score
    under a session is what lets `/admin` show one logical interaction
    instead of a flat stream of gateway calls (see
    `docs/tracing-in-admin.md` / ADR 0008)."""

    CHAT = "CHAT"
    EVAL = "EVAL"
    INGESTION = "INGESTION"


class SpanKind(StrEnum):
    """The layer a `TraceSpan` was emitted from. `MODEL_ATTEMPT` carries the
    `ai_gateway.tracing.CallEvent` fields (one provider attempt);
    `GATEWAY_CALL` is the enclosing `AIGateway.chat`/`stream` orchestration;
    `FLOW_METHOD` a `RagFlow`/orchestration step with no more specific kind
    below (e.g. `evals.runner`'s whole-case span); `TOOL` a bounded tool-loop
    execution;
    `KV_CACHE_HIT` a reply served from `AIGateway.chat`'s exact-match Redis
    cache (`ai_gateway.cache.KVCache`) without a model attempt;
    `SEMANTIC_CACHE_HIT` a reply served from an embedding-similarity cache
    (`ai_gateway.cache.SemanticCache`) instead of a fresh model call — no live
    call path emits this today, since `SemanticCache` is currently unused
    (ADR 0006); `CACHE_LOOKUP`/`CACHE_WRITE` bound the cache round-trips
    themselves (`AIGateway.chat`), spanned hit *or* miss so a slow/failing
    cache isn't just unexplained latency inside the call;
    `GUARDRAIL` one guardrail pass over user input or model output
    (`RagFlow._apply_input_guardrails`/`_redact_output_pii`) — a block
    short-circuits the whole turn, so it needs to be visible as the reason
    a turn made no model call;
    `AI_TOOL_DOMAIN_EXEMPLARS` the tool router's Layer 1a embedding-ranked
    vector lookup over `AiToolDomainExemplar`
    (`ToolRouter._retrieve_domain_candidates`) that narrows the query to
    candidate `ToolDomain`s; `AI_TOOL_EXEMPLARS` the router's Layer 2
    embedding-ranked vector lookup over `AiToolExemplar`
    (`ToolRouter._retrieve`) that ranks tools within the confirmed domain;
    `RETRIEVAL` the `search_documents` tool's dense+sparse+RRF+rerank
    pipeline (`tools.documents.search`) and each step within it (per-channel
    search, fusion, rerank); `EMBEDDING` one successful embedding pass
    (the query embed shared by the dense/graph channels, the router's
    exemplar lookups) — distinct from `EMBEDDING_FAILURE`, which is the
    failure-only span the exporter derives a score from;
    `INGESTION` one document file's
    parse/chunk/enrich/embed pipeline (`ingestion.sync.sync_document_file`);
    `EMBEDDING_FAILURE` one failed `ai_gateway.embeddings.embed_text` model
    attempt — failures only, since an embed runs per query per channel (and per
    chunk while ingesting) and `embed_text` swallows the error, so without this
    span a broken embedder looks like an empty retrieval channel rather than a
    fault (the exporter derives an `embedding_failed` score from it).

    `CHAT` is `RagFlow.chat_reply`; `ROUTING` is `ToolRouter.select_tools`
    (both routing layers, bounding the
    `AI_TOOL_DOMAIN_EXEMPLARS`/`AI_TOOL_EXEMPLARS` spans nested under it);
    `SUMMARY` is `agents.memory.condense_history`; `JUDGE` is one
    `JudgeModule` scoring call in `evals.runner`."""

    GATEWAY_CALL = "GATEWAY_CALL"
    MODEL_ATTEMPT = "MODEL_ATTEMPT"
    FLOW_METHOD = "FLOW_METHOD"
    TOOL = "TOOL"
    KV_CACHE_HIT = "KV_CACHE_HIT"
    SEMANTIC_CACHE_HIT = "SEMANTIC_CACHE_HIT"
    CACHE_LOOKUP = "CACHE_LOOKUP"
    CACHE_WRITE = "CACHE_WRITE"
    GUARDRAIL = "GUARDRAIL"
    AI_TOOL_DOMAIN_EXEMPLARS = "AI_TOOL_DOMAIN_EXEMPLARS"
    AI_TOOL_EXEMPLARS = "AI_TOOL_EXEMPLARS"
    RETRIEVAL = "RETRIEVAL"
    EMBEDDING = "EMBEDDING"
    INGESTION = "INGESTION"
    EMBEDDING_FAILURE = "EMBEDDING_FAILURE"
    CHAT = "CHAT"
    ROUTING = "ROUTING"
    SUMMARY = "SUMMARY"
    JUDGE = "JUDGE"


class ScoreType(StrEnum):
    """Value shape of a `TraceScore` — mirrors the data types
    `score_current_trace` already emits (NUMERIC cost/latency, CATEGORICAL
    router-degraded cause, BOOLEAN pass/fail)."""

    NUMERIC = "NUMERIC"
    CATEGORICAL = "CATEGORICAL"
    BOOLEAN = "BOOLEAN"


class TraceSession(SQLModel, table=True):
    """One logical interaction — the correlation root every `LlmUsage` row and
    `TraceScore` hangs off (ADR 0008), and the join key experiment/drift
    analysis reads (`experiments.service`, `observability.drift`).

    Its `id` is the Hatchet `workflow_run_id` when the work ran as a task
    (ADR 0021), so the same id resolves in the Hatchet dashboard and in
    Jaeger; non-task entry points (`just eval`, `just ingest`) fall back to a
    generated `uuid7()`. Seeded from the request/thread/user context already
    propagated by `middlewares` + `pkg.logging_utils`, so a session links back
    to the request that produced it.

    Note this no longer roots a *span* tree: span waterfalls live in Jaeger
    (sampled), not this database. What stays here is what has to be complete
    and queryable — token/cost (`LlmUsage`) and quality (`TraceScore`)."""

    __tablename__ = "trace_sessions"

    id: str = Field(default_factory=uuid7, primary_key=True)
    kind: TraceSessionKind = Field(sa_column=Column(String, nullable=False, index=True))
    user_id: int | None = Field(default=None, index=True)
    thread_id: str | None = Field(default=None, index=True)
    request_id: str | None = Field(default=None, index=True)
    # Set only when `kind == EVAL`, linking the session to the `EvalRun` whose
    # case produced it (so an eval result drills down to its own trace).
    eval_run_id: str | None = Field(default=None, index=True)
    total_cost_usd: float | None = Field(default=None)
    total_tokens: int | None = Field(default=None)
    span_count: int = Field(default=0)
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    ended_at: datetime | None = Field(default=None)


class LlmUsage(SQLModel, table=True):
    """One model attempt's billing + latency facts — what this database keeps
    of a chat turn now that full span waterfalls go to Jaeger instead
    (ADR 0021, superseding ADR 0010's archive machinery).

    Written by `observability.otel.UsageSpanProcessor` from the attributes
    `ai_gateway.tracing.OtelTracer` already puts on a `MODEL_ATTEMPT` span —
    that tracer is the only source of this data, since Hatchet's own
    instrumentation sees task boundaries and knows nothing about model calls.
    One row per *attempt*, so a fallback chain that retried three providers
    writes three rows; that's deliberate, since the cost of a failed attempt
    is still real money.

    Unlike the trace export, this is **never sampled**: `/admin/stats` and
    `daily_stats` are spend figures, and a 10% sample of spend is not a
    number anyone can act on. `duration_ms`/`outcome` are here rather than
    inferred because `observability.drift` computes p95 latency and error
    rate from them.

    Native-partitioned by day on `started_at` (`pg_partman`) — Postgres
    requires the partition key in the primary key, hence the composite
    `(id, started_at)` PK. Retention is pg_partman's own partition drop
    (TRACE_RETENTION_DAYS); there is no archiver any more.

    `id` is OTel's own span-id space (16 hex chars), not `uuid7()`, so a row
    can be matched back to the span it came from in Jaeger."""

    __tablename__ = "llm_usage"

    id: str = Field(primary_key=True)
    session_id: str = Field(foreign_key="trace_sessions.id", index=True)
    model_id: str | None = Field(default=None, index=True)
    provider: str | None = Field(default=None, index=True)
    outcome: str | None = Field(default=None)  # success | failure | skipped_circuit_open
    input_tokens: int | None = Field(default=None)
    output_tokens: int | None = Field(default=None)
    cost_usd: float | None = Field(default=None)
    ttft_ms: float | None = Field(default=None)
    duration_ms: float | None = Field(default=None)
    started_at: datetime = Field(default_factory=naive_utcnow, primary_key=True, index=True)


class TraceScore(SQLModel, table=True):
    """A deterministic or judge score attached to a session (optionally a
    specific span) — the sink for what `score_current_trace` emits today
    (`cost_usd`, `tool_compliance`, `router_degraded`) plus every eval
    `Criterion` result, now queryable in our own DB rather than only in
    Langfuse. `value_num` xor `value_str` per `data_type`.

    Never sampled — `observability.drift` compares a 7-day window against a
    21-day baseline, so gaps would show up as drift that isn't there.

    Native-partitioned by day on `created_at` (`pg_partman`), same
    composite-PK rationale as `LlmUsage`; retention is partman's own drop
    (TRACE_RETENTION_DAYS), not an archiver (ADR 0021)."""

    __tablename__ = "trace_scores"

    id: str = Field(default_factory=uuid7, primary_key=True)
    session_id: str = Field(foreign_key="trace_sessions.id", index=True)
    span_id: str | None = Field(default=None, index=True)
    name: str = Field(index=True)
    data_type: ScoreType = Field(sa_column=Column(String, nullable=False))
    value_num: float | None = Field(default=None)
    value_str: str | None = Field(default=None)
    comment: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow, primary_key=True, index=True)


class JobCheckpoint(SQLModel, table=True):
    """One row per `(name, run_date)` — a durable, queryable claim +
    completion marker for a self-scheduled job's daily run (e.g.
    `observability.scheduler`'s trace-archive job, `name="archive_trace"`,
    ADR 0010), so it doesn't need its own bespoke persistence and multiple
    processes/replicas racing to run the same day's job can't both succeed
    at once: inserting the row *is* the atomic claim — a unique-constraint
    violation on a concurrent insert for the same `(name, run_date)` means
    someone else already claimed it
    (`storages.postgres.store.PostgresJobCheckpointStore.claim_daily_run`).

    Two-phase (`claimed_at` set immediately, `completed_at` only once the
    job actually finishes) rather than one timestamp so a crash mid-run
    doesn't strand the day unretried until tomorrow: a claim whose
    `completed_at` is still `NULL` after `claim_daily_run`'s staleness
    window is treated as orphaned and can be re-claimed (stolen) by the
    next caller to check, self-instance or otherwise. The composite PK also
    means every past run stays as a row, a free audit trail."""

    # Not "checkpoints" — LangGraph's own `AsyncPostgresSaver` already owns
    # a table by that name in this DB (chat_graph's thread state), and this
    # is a distinct, unrelated concept.
    __tablename__ = "job_checkpoints"

    name: str = Field(primary_key=True)
    run_date: date = Field(primary_key=True)
    claimed_at: datetime = Field(default_factory=naive_utcnow)
    completed_at: datetime | None = Field(default=None)


class DailyStat(SQLModel, table=True):
    """One denormalized rollup row per UTC day, computed by
    `observability.daily_stats` (mirrors the trace-archive job's
    two-phase-claim shape, ADR 0010) from `trace_spans`/`trace_sessions`/
    `chat_thread_owners` once that day is fully over — so a dashboard reads
    one row instead of re-aggregating potentially-archived trace partitions.
    `date` is `YYYYMMDD` (not a native `date` column) since nothing here
    ever needs range comparisons on it — every query is by exact day, and
    the archiver's own partition-day encoding (`trace_spans_p<YYYYMMDD>`)
    uses the same string shape. `models` is a JSON list of per-
    `"provider:model"` breakdowns (`{"id", "provider", "model",
    "input_tokens", "output_tokens", "cost_usd", "success_calls",
    "error_calls"}` — the latter two counting `MODEL_ATTEMPT` spans by
    `TraceSpan.outcome`) — no separate table since it's small and always
    read as a unit with its parent day."""

    __tablename__ = "daily_stats"

    date: str = Field(primary_key=True)
    total_input_tokens: int = Field(default=0)
    total_output_tokens: int = Field(default=0)
    total_cost_usd: float = Field(default=0.0)
    total_threads_created: int = Field(default=0)
    total_sessions_created: int = Field(default=0)
    models: list[dict] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class SyncedPrompt(SQLModel, table=True):
    """A named system prompt, synced from source (`data/prompts/*.yaml`,
    via `prompts.loader.all_prompts`) by `just sync-prompts`. The YAML file
    stays the runtime source of truth (`prompts.loader.load_prompt`) — this
    row only lets a future admin dashboard browse/version the catalog
    without reading the repo. `content_hash` drives incremental re-sync,
    same shape as `EvalSuite`/`FewShotExample`, minus any embedding column
    (prompts aren't retrieved by similarity)."""

    __tablename__ = "prompts"

    id: str = Field(default_factory=uuid7, primary_key=True)
    name: str = Field(unique=True, index=True)
    description: str = Field(default="")
    prompt: str
    content_hash: str = Field(default="")
    synced_at: datetime = Field(default_factory=naive_utcnow)


class SyncedPromptVersion(SQLModel, table=True):
    """A superseded snapshot of a `SyncedPrompt` row, captured the moment a
    content-changing `just sync-prompts` is about to overwrite it — the
    live YAML file (`data/prompts/*.yaml`) only ever holds the *current*
    text, so this is the only place a prior version survives. One row per
    replaced version; `/admin`'s prompt detail view lists these newest
    first by `archived_at`."""

    __tablename__ = "prompt_versions"

    id: str = Field(default_factory=uuid7, primary_key=True)
    prompt_name: str = Field(index=True)
    description: str = Field(default="")
    prompt: str
    content_hash: str = Field(default="")
    synced_at: datetime
    archived_at: datetime = Field(default_factory=naive_utcnow)


class SyncedCriterion(SQLModel, table=True):
    """A named eval criterion, synced from source (`evals.runner.Criterion`
    + `JUDGE_RUBRICS`/`CODE_CRITERION_DESCRIPTIONS`/`CRITERION_THRESHOLDS`)
    by `just sync-criteria`. Code stays the runtime source of truth (a
    criterion still only actually scores through `CODE_CRITERIA`/
    `JUDGE_RUBRICS`) — this row lets `/admin` list every criterion and its
    description/threshold without importing Python, same shape as
    `SyncedPrompt` except `id` holds the criterion's own name value directly
    rather than a generated uuid — `evals.runner.Criterion` already gives it
    a fixed, stable identity, so a separate uuid would just be a second name
    for the same thing."""

    __tablename__ = "criteria"

    id: str = Field(primary_key=True)
    case_type: str
    description: str = Field(default="")
    threshold: float | None = Field(default=None)
    content_hash: str = Field(default="")
    synced_at: datetime = Field(default_factory=naive_utcnow)


class EvalSuite(SQLModel, table=True):
    """A named eval suite, synced from source (`evals` `GOLDEN_SET`)
    by `just sync-evals`. Source stays the source of truth for *what* is
    correct; this row just lets the dashboard know the suite exists without
    importing Python, so an admin can run it. `content_hash` drives
    incremental re-sync, the same embed-authored-content/hash-and-upsert shape
    as the tool catalog / few-shot bank (minus the embedding — eval cases
    aren't embedded)."""

    __tablename__ = "eval_suites"

    id: str = Field(default_factory=uuid7, primary_key=True)
    name: str = Field(unique=True, index=True)
    description: str | None = Field(default=None)
    content_hash: str = Field(default="")
    synced_at: datetime = Field(default_factory=naive_utcnow)


class EvalCaseRow(SQLModel, table=True):
    """One synced `evals.runner.EvalCase`. Columns mirror that model;
    `criteria` is a plain JSON list of criterion names. `case_type` is
    `evals.runner.CaseType`, derived (not authored) from `criteria` by
    `evals.catalog.case_row`. `case_id` is the source case's own id (unique
    within a suite), `content_hash` scopes incremental re-sync to the
    individual case. `student_attempt`/`grade`/`school`/`expected_tool_args`
    are only ever populated for admin-imported datasets (`evals.dataset_io`)
    — the golden-set's `case_row` mapping leaves them `None`, since nothing
    reads them back for that suite today; they exist so an imported suite
    round-trips through export byte-for-byte."""

    __tablename__ = "eval_cases"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="eval_suites.id", index=True)
    case_id: str = Field(index=True)
    task: str
    question: str
    student_attempt: str | None = Field(default=None)
    grade: str | None = Field(default=None)
    school: str | None = Field(default=None)
    expected_answer: str | None = Field(default=None)
    expected_tool: str | None = Field(default=None)
    expected_tool_domain: str | None = Field(default=None)
    expected_tool_args: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    criteria: list[str] = Field(sa_column=Column(JSON, nullable=False))
    case_type: str = Field(default="CODE_EVAL")
    content_hash: str = Field(default="")


class EvalRun(SQLModel, table=True):
    """One admin-triggered run of a suite against a chosen model. `model` /
    `judge_model` record the admin's selection — the model *under test* — with
    `None` meaning "the settings-driven chains" (see the model-selection
    section of `docs/tracing-in-admin.md`). `case_ids` records which cases of
    the suite were requested (`None` = the whole suite), so a later query can
    tell which cases a still-RUNNING run covers. Aggregates are filled in on
    completion so the runs list needn't re-aggregate `EvalCaseResult`."""

    __tablename__ = "eval_runs"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="eval_suites.id", index=True)
    triggered_by: int | None = Field(default=None)  # admin user id
    model: str | None = Field(default=None)  # "provider:model" under test
    judge_model: str | None = Field(default=None)
    case_ids: list[str] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    status: str = Field(default="RUNNING", index=True)  # RUNNING | DONE | ERROR
    passed_count: int | None = Field(default=None)
    total_count: int | None = Field(default=None)
    criterion_means: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    ended_at: datetime | None = Field(default=None)


class EvalCaseResult(SQLModel, table=True):
    """Per-case outcome of an `EvalRun`. `provider`/`model` are the *served*
    model captured by `evals.runner._ModelCaptureTracer`, which can
    differ from the run's requested `model` when no single model was pinned.
    `session_id` links to the `TraceSession` this case produced, for
    drill-down from a result to its full trace. Unique on `(run_id, case_id)`
    so a case task reassigned after a worker crash
    upserts in place instead of duplicating the row — see
    `PostgresEvalRunStore.add_result`. `passed` is `None` for a placeholder
    row written the moment the case's trace session opens, before the case
    has actually finished (`evals.tasks._score_and_persist`'s
    `on_session_open` callback) — this is what lets `session_id` (and thus a
    trace link) show up in `/admin` while the case is still running, rather
    than only once it completes; the same row is updated in place with the
    real outcome when scoring finishes."""

    __tablename__ = "eval_case_results"
    __table_args__ = (UniqueConstraint("run_id", "case_id", name="uq_eval_case_results_run_case"),)

    id: str = Field(default_factory=uuid7, primary_key=True)
    run_id: str = Field(foreign_key="eval_runs.id", index=True)
    case_id: str = Field(index=True)
    session_id: str | None = Field(default=None)
    passed: bool | None = Field(default=None)
    scores: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    provider: str | None = Field(default=None)
    model: str | None = Field(default=None)
    duration_ms: float | None = Field(default=None)
    notes: str | None = Field(default=None)


class RetrievalEvalSuite(SQLModel, table=True):
    """A named retrieval-eval dataset: a labelled query→relevant-chunk set an
    admin imported (`evals.retrieval_dataset_io`), distinct from the
    answer-quality `EvalSuite` because the case shape differs (query + relevant
    chunk ids vs. task + criteria). Unlike `EvalSuite` these are always
    admin-imported, never code-synced — `content_hash` is just an import marker."""

    __tablename__ = "retrieval_eval_suites"

    id: str = Field(default_factory=uuid7, primary_key=True)
    name: str = Field(unique=True, index=True)
    description: str | None = Field(default=None)
    content_hash: str = Field(default="")
    synced_at: datetime = Field(default_factory=naive_utcnow)


class RetrievalEvalCaseRow(SQLModel, table=True):
    """One labelled retrieval case (mirrors `evals.retrieval.RetrievalEvalCase`).
    `relevant_chunk_ids` is the ground-truth chunk id set a correct retrieval
    must surface; an empty list means the case is skipped at scoring time (no
    labels to score against). `case_id` is the source case's own id (unique
    within a suite)."""

    __tablename__ = "retrieval_eval_cases"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="retrieval_eval_suites.id", index=True)
    case_id: str = Field(index=True)
    query: str
    relevant_chunk_ids: list[str] = Field(sa_column=Column(JSON, nullable=False))
    content_hash: str = Field(default="")


class RetrievalEvalRun(SQLModel, table=True):
    """One admin-triggered retrieval-eval run. `config` snapshots the per-run
    retrieval overrides (`evals.retrieval.RetrievalRunConfig`) the run used, so
    two runs are directly comparable and reproducible — this is what makes the
    feature an A/B tool rather than a re-run. `k_values` records the metric
    cutoffs, `aggregate` the denormalized macro-averaged IR metrics (filled on
    completion so the runs list needn't re-aggregate `RetrievalEvalCaseResult`).
    `case_ids` = None means the whole suite ran."""

    __tablename__ = "retrieval_eval_runs"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="retrieval_eval_suites.id", index=True)
    triggered_by: int | None = Field(default=None)  # admin user id
    case_ids: list[str] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    status: str = Field(default="RUNNING", index=True)  # RUNNING | DONE | ERROR
    config: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    k_values: list[int] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    aggregate: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    scored_count: int | None = Field(default=None)
    skipped_count: int | None = Field(default=None)
    total_count: int | None = Field(default=None)
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    ended_at: datetime | None = Field(default=None)


class RetrievalEvalCaseResult(SQLModel, table=True):
    """Per-case outcome of a `RetrievalEvalRun`: the ranked `retrieved` chunk ids
    and the per-case IR `metrics`. Unique on `(run_id, case_id)` so a redelivered
    task upserts in place rather than duplicating — same idempotency contract as
    `EvalCaseResult`. `session_id` is reserved for an optional per-case trace
    link (unused today)."""

    __tablename__ = "retrieval_eval_case_results"
    __table_args__ = (
        UniqueConstraint("run_id", "case_id", name="uq_retrieval_eval_case_results_run_case"),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    run_id: str = Field(foreign_key="retrieval_eval_runs.id", index=True)
    case_id: str = Field(index=True)
    query: str = Field(default="")
    retrieved: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    metrics: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    session_id: str | None = Field(default=None)
    notes: str | None = Field(default=None)


@dataclass
class EvalCaseStatus:
    """The latest outcome for one case across all of a suite's runs — not a
    table, just `PostgresEvalRunStore.case_statuses_for_suite`'s per-case
    query result."""

    latest_result: EvalCaseResult
    latest_run: EvalRun


@dataclass
class SuiteCaseStatuses:
    """Result of `EvalRunStore.case_statuses_for_suite` — `by_case_id` only
    has entries for cases with at least one result ever; a case missing from
    it has never been run. `universal_running_since`/`running_case_started_at`
    together tell the caller which cases a currently-RUNNING run covers, keyed
    by *when* that run started rather than a flat bool/set: a case is only
    truly "in progress" if the covering RUNNING run started after that case's
    own latest result, not merely because some RUNNING run exists somewhere.
    Without that comparison, one orphaned whole-suite run (`case_ids=None`)
    that never finishes would permanently show every case as "in progress" —
    including a case re-run individually afterward with a fresher completed
    result. `universal_running_since` is the latest `started_at` among RUNNING
    runs with `case_ids=None` (the whole suite), or `None` if none are
    running; `running_case_started_at` maps each case id touched by a scoped
    (`case_ids` not `None`) RUNNING run to that run's `started_at` (the max,
    if more than one covers the same case)."""

    by_case_id: dict[str, EvalCaseStatus]
    universal_running_since: datetime | None
    running_case_started_at: dict[str, datetime]


# ---------------------------------------------------------------------------
# ML lifecycle: experiments (A/B + canary), feedback→training-data curation,
# fine-tuning jobs, and drift reports. These back the "production ML
# lifecycle" surface (docs/mlops/) — the deferred LLMOps block. See
# docs/adr/0014..0016 for the design rationale.
# ---------------------------------------------------------------------------


class ExperimentKind(StrEnum):
    """What an `Experiment` is for. `AB_TEST` splits traffic across two or
    more equally-legitimate variants to *measure* which performs better;
    `CANARY` ships one candidate variant to a small slice of traffic to
    *de-risk* a rollout, with an automated health check that promotes or
    rolls it back (`experiments.canary`). Same table, different decision
    procedure — hence one enum rather than two tables."""

    AB_TEST = "AB_TEST"
    CANARY = "CANARY"


class ExperimentStatus(StrEnum):
    """Lifecycle of an `Experiment`. Only `RUNNING` experiments affect live
    traffic (`experiments.service.active_experiment`); every other state is
    inert. `PROMOTED`/`ROLLED_BACK` are the two terminal canary verdicts the
    scheduled health check writes; `COMPLETED` is the manual A/B stop."""

    DRAFT = "DRAFT"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PROMOTED = "PROMOTED"
    ROLLED_BACK = "ROLLED_BACK"


class ExperimentUnitScope(StrEnum):
    """What a variant assignment is *sticky* to. `USER` keeps a given user on
    one variant across all their threads (the default — avoids a jarring
    behaviour change mid-conversation-history); `THREAD` buckets per
    conversation. The scope decides which id the deterministic bucketer hashes
    (`experiments.assignment.assign`)."""

    USER = "user"
    THREAD = "thread"


class Experiment(SQLModel, table=True):
    """One A/B test or canary rollout. `variants` is a JSON list of
    `experiments.models.Variant` dicts (`key`, `weight`, and an `overrides`
    block of `RagContext` fields — `chat_model_chain`, `chat_system_prompt`,
    `chat_temperature`); the concrete `"provider:model"` strings inside a
    chain override are supplied by the admin at creation time (picked from
    `GET /admin/evals/models`, i.e. the gateway's own `known_model_ids`), so
    no business-domain code ever names a model — the model-routing-is-config
    rule still holds. `guardrails` is a JSON `experiments.models.CanaryGuard`
    (unused for `AB_TEST`): the metric ceilings the scheduled canary check
    (`experiments.canary`) auto-rolls-back on. Stored as JSON rather than
    child tables because a variant set is small, immutable once running, and
    always read as a unit with its parent."""

    __tablename__ = "experiments"

    id: str = Field(default_factory=uuid7, primary_key=True)
    name: str = Field(unique=True, index=True)
    kind: ExperimentKind = Field(sa_column=Column(String, nullable=False))
    status: ExperimentStatus = Field(
        default=ExperimentStatus.DRAFT,
        sa_column=Column(
            String, nullable=False, index=True, server_default=ExperimentStatus.DRAFT.value
        ),
    )
    unit_scope: ExperimentUnitScope = Field(
        default=ExperimentUnitScope.USER,
        sa_column=Column(String, nullable=False, server_default=ExperimentUnitScope.USER.value),
    )
    description: str | None = Field(default=None)
    variants: list[dict] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    guardrails: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    created_by: int | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)
    decided_at: datetime | None = Field(default=None)


class ExperimentAssignment(SQLModel, table=True):
    """The variant one unit (a user or a thread, per the experiment's
    `unit_scope`) was bucketed into — persisted so an assignment is *sticky*
    and *auditable* even though the bucketing itself is a pure deterministic
    hash (`experiments.assignment.assign`) that would recompute the same
    answer anyway. Persisting it also lets the results query
    (`experiments.service.experiment_results`) join real sessions back to the
    variant that produced them. `session_id` links the assignment to the
    first `trace_sessions` row it influenced. Unique on
    `(experiment_id, unit_id)` — one variant per unit per experiment."""

    __tablename__ = "experiment_assignments"
    __table_args__ = (
        UniqueConstraint("experiment_id", "unit_id", name="uq_experiment_assignments_unit"),
    )

    id: str = Field(default_factory=uuid7, primary_key=True)
    experiment_id: str = Field(foreign_key="experiments.id", index=True)
    unit_id: str = Field(index=True)
    variant_key: str
    session_id: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)


class TrainingExampleSource(StrEnum):
    """Where a curated `TrainingExample` came from. `FEEDBACK_UP`/
    `FEEDBACK_DOWN` are harvested from `ChatMessageFeedback` (thumbs);
    `EVAL_PASS` from a passed `EvalCaseResult`; `MANUAL` from an admin adding
    one directly. The source decides the default polarity (a `DOWN` example is
    a *negative* — kept for analysis, never exported into a fine-tune file)."""

    FEEDBACK_UP = "FEEDBACK_UP"
    FEEDBACK_DOWN = "FEEDBACK_DOWN"
    EVAL_PASS = "EVAL_PASS"
    MANUAL = "MANUAL"


class TrainingExampleStatus(StrEnum):
    """Review state of a curated `TrainingExample`. Harvested rows land
    `PENDING`; an admin (`PATCH /admin/training-data/{id}`) moves them to
    `APPROVED` (eligible for a fine-tune export) or `REJECTED`. `EXPORTED` is
    stamped by `finetune.export` when a row is written into a training file,
    so the same example isn't silently reused across successive fine-tunes
    without an explicit re-approval."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPORTED = "EXPORTED"


class TrainingExample(SQLModel, table=True):
    """One curated (prompt, completion) pair harvested from production
    signal — the bridge between "feedback loops" and "fine-tuning" in the ML
    lifecycle. The message text is *snapshotted* onto the row at harvest time
    (`feedback.harvest`), not referenced by pointer: the source
    conversation lives in LangGraph's checkpointer and could be edited or
    deleted, but a training corpus must be immutable once curated.
    `dedupe_key` is a deterministic, source-specific key
    (`feedback:<thread>:<index>`, `eval:<run>:<case>`) with a unique index,
    so re-running a harvest is idempotent — an already-captured example is
    upserted, not duplicated. `rating` mirrors the source thumbs where one
    exists. `tags`/`meta` are free-form JSON for slicing the corpus."""

    __tablename__ = "training_examples"

    id: str = Field(default_factory=uuid7, primary_key=True)
    dedupe_key: str = Field(unique=True, index=True)
    source: TrainingExampleSource = Field(sa_column=Column(String, nullable=False, index=True))
    status: TrainingExampleStatus = Field(
        default=TrainingExampleStatus.PENDING,
        sa_column=Column(
            String, nullable=False, index=True, server_default=TrainingExampleStatus.PENDING.value
        ),
    )
    prompt: str
    completion: str
    rating: FeedbackRating | None = Field(default=None, sa_column=Column(String, nullable=True))
    thread_id: str | None = Field(default=None, index=True)
    message_index: int | None = Field(default=None)
    session_id: str | None = Field(default=None)
    tags: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    meta: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    reviewed_by: int | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)


class FineTuneJobStatus(StrEnum):
    """Lifecycle of a `FineTuneJob`. `PREPARING` = building/uploading the
    training file; `RUNNING` = the (simulated) training loop; `SUCCEEDED`
    stamps a `result_model_id` registered with the gateway
    (`ai_gateway.registry`). Mirrors the state machine a real provider
    fine-tune API (OpenAI/Together/etc.) exposes, so swapping the simulated
    runner for a real one is a body change, not a schema change."""

    PENDING = "PENDING"
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class FineTuneJob(SQLModel, table=True):
    """One fine-tuning run over the approved `TrainingExample` corpus. The
    training itself is *simulated* in this repo (`finetune.jobs` produces a
    plausible descending loss curve rather than calling a GPU) — but every
    surrounding artefact is real: the JSONL training file is built from real
    approved examples and stored in the object store (`training_file_key`),
    the job lifecycle is durable and orchestrator-driven, and on success
    `result_model_id` is registered with the gateway so it prices/traces like
    any other model. `hyperparams`/`metrics` are JSON (`{epochs, learning_rate}`
    / `{final_loss, loss_curve, dataset_size}`)."""

    __tablename__ = "finetune_jobs"
    model_config = {"protected_namespaces": ()}

    id: str = Field(default_factory=uuid7, primary_key=True)
    base_model: str
    suffix: str
    status: FineTuneJobStatus = Field(
        default=FineTuneJobStatus.PENDING,
        sa_column=Column(
            String, nullable=False, index=True, server_default=FineTuneJobStatus.PENDING.value
        ),
    )
    dataset_size: int = Field(default=0)
    training_file_key: str | None = Field(default=None)
    result_model_id: str | None = Field(default=None)
    hyperparams: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    metrics: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    error: str | None = Field(default=None)
    created_by: int | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)
    started_at: datetime | None = Field(default=None)
    ended_at: datetime | None = Field(default=None)


class DriftReport(SQLModel, table=True):
    """One denormalized drift snapshot per UTC day, computed by
    `observability.drift` (same two-phase-claim self-scheduled shape as
    `daily_stats`). Compares a recent window against a baseline window across
    quality/cost/latency/feedback metrics; `metrics` is a JSON list of
    `observability.drift.MetricDrift` dicts (`name`, `recent`, `baseline`,
    `delta`, `drift_ratio`, `threshold`, `breached`). `any_breach` is the
    top-line "should someone look" flag that drives the `drift_detected`
    alert. `date` is `YYYYMMDD`, same encoding as `daily_stats` — always read
    by exact day."""

    __tablename__ = "drift_reports"

    date: str = Field(primary_key=True)
    recent_window_days: int = Field(default=7)
    baseline_window_days: int = Field(default=21)
    metrics: list[dict] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    any_breach: bool = Field(default=False, index=True)
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)
