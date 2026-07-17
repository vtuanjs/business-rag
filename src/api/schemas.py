"""Request/response Pydantic models for the FastAPI surface (`api/app.py`) —
split out so route signatures and the service-layer logic that fills them in
(`api/service.py`) can both import the shapes without importing each other."""

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from experiments.models import CanaryGuard, Variant
from storages.postgres.models import (
    DocumentAclPrincipalType,
    ExperimentKind,
    ExperimentStatus,
    ExperimentUnitScope,
    FeedbackRating,
    FineTuneJobStatus,
    TrainingExampleStatus,
)

# Server-side backstop on free-text request bodies — the web UI enforces the
# same limits client-side, but that's only a UX nicety; these are what
# actually prevent an oversized/abusive payload from reaching a model call.
MAX_CHAT_MESSAGE_LENGTH = 8000
MAX_THREAD_TITLE_LENGTH = 200
MAX_DOCUMENT_TITLE_LENGTH = 200
MAX_FEEDBACK_COMMENT_LENGTH = 2000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)
    thread_id: str | None = None
    # Path returned by POST /files, e.g. "/files/<key>".
    image_path: str | None = None


class RenameThreadRequest(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_THREAD_TITLE_LENGTH)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatThreadSummary(BaseModel):
    thread_id: str
    title: str
    created_at: str
    pinned: bool


class ChatThreadPage(BaseModel):
    threads: list[ChatThreadSummary]
    has_more: bool


class ChatThreadDetail(BaseModel):
    thread_id: str
    messages: list[ChatMessage]
    has_more: bool
    # Pass back as `before` to fetch the next (older) page; `None` once
    # `has_more` is False.
    next_before: int | None = None


class ChatMessageFeedbackRequest(BaseModel):
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=MAX_FEEDBACK_COMMENT_LENGTH)


class ChatMessageFeedbackResponse(BaseModel):
    id: str
    thread_id: str
    message_index: int
    rating: FeedbackRating
    comment: str | None = None
    created_at: datetime


class DocumentRequest(BaseModel):
    """`POST /documents` body — creates one document (a container) and
    registers one or more already-uploaded files for ingestion. Each entry of
    `source_uris` is a `/files/<key>` path returned by `POST /files`, never
    raw bytes (mirrors the existing upload-then-reference convention, ADR
    0005). A document can hold multiple files/sub-documents.

    `valid_from` is the content's as-of date (when its facts became true) —
    applied to every file in this request, and distinct from the upload
    timestamp. Omit it when the content isn't date-sensitive."""

    source_uris: list[str] = Field(min_length=1)
    title: str | None = None
    collection_id: str | None = None
    valid_from: date | None = None


class AddDocumentFilesRequest(BaseModel):
    """`POST /documents/{id}/files` body — adds one or more files
    (sub-documents) to an existing document container and ingests them.

    `supersedes` marks an existing file in the same container as replaced by
    the file(s) added here, once they have ingested — the durable correction
    path: the old file stops being retrieved but its rows survive, so old
    citations still resolve and the replacement is auditable."""

    source_uris: list[str] = Field(min_length=1)
    valid_from: date | None = None
    supersedes: str | None = None


class RenameDocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_DOCUMENT_TITLE_LENGTH)


class RenameDocumentFileRequest(BaseModel):
    """`PATCH /documents/{id}/files/{file_id}` body — sets one file's
    (sub-document's) display title."""

    title: str = Field(min_length=1, max_length=MAX_DOCUMENT_TITLE_LENGTH)


class SetValidFromRequest(BaseModel):
    """`PUT /documents/{id}/files/{file_id}/valid-from` body — corrects one
    file's as-of date. `null` clears it.

    Deliberately its own endpoint rather than a field on the rename PATCH:
    the date is part of every chunk's embedded text (`ingestion.enrich`), so
    setting it re-runs the whole ingestion pipeline for that file in the
    background. That's a real side effect and a real cost, and it should be
    visible in the URL rather than buried in a rename body."""

    valid_from: date | None = None


class DocumentResponse(BaseModel):
    id: str
    collection_id: str | None
    # A container has no single source_uri (each file carries its own); kept
    # nullable for backward-compatible serialization.
    source_uri: str | None = None
    title: str | None
    mime: str | None
    status: str
    page_count: int | None
    file_count: int = 0
    created_at: datetime
    updated_at: datetime
    # Set only by `POST /documents`/`POST /documents/{id}/files` — the id of
    # the first `IngestionJob` row created synchronously in that request, so
    # the client can start polling `GET /ingestion-jobs/{id}` immediately
    # without a second lookup. `None` on `GET /documents`.
    latest_job_id: str | None = None


class DocumentPage(BaseModel):
    items: list[DocumentResponse]
    has_more: bool
    total: int


class ChunkResponse(BaseModel):
    """One retrieval unit, for `/admin`'s read-only chunk inspector.

    Carries `context_header` and `text` as separate fields because that split
    is the whole point of looking: the header (as-of date + the enrich pass's
    situating sentence) is what gets *embedded* and full-text indexed, while
    `text` alone is what the model is shown. `embedding_present` rather than
    the vector itself — a 768-dim float array per chunk is unreadable and
    would dwarf the response; whether a chunk embedded at all is the actual
    diagnostic."""

    id: str
    document_id: str
    document_file_id: str | None
    ordinal: int
    text: str
    context_header: str | None
    page_no: int | None
    section_path: str | None
    figure_key: str | None
    embedding_present: bool
    created_at: datetime


class ChunkPage(BaseModel):
    items: list[ChunkResponse]
    total: int


class DocumentFileResponse(BaseModel):
    """One file (sub-document) within a document container — mirrors
    `storages.postgres.models.DocumentFile`."""

    id: str
    document_id: str
    source_uri: str
    title: str | None
    filename: str | None
    mime: str | None
    status: str
    page_count: int | None
    valid_from: date | None = None
    superseded_by_id: str | None = None
    created_at: datetime
    updated_at: datetime
    latest_job_id: str | None = None


class DocumentFileListResponse(BaseModel):
    items: list[DocumentFileResponse]


class GraphNode(BaseModel):
    """One entity extracted from a document (`ingestion.entities`) —
    mirrors `storages.postgres.models.Entity`."""

    id: str
    label: str
    type: str
    description: str | None


class GraphEdge(BaseModel):
    """One relation between two entities within the same document —
    mirrors `storages.postgres.models.EntityRelation`."""

    source: str
    target: str
    relation: str
    description: str | None


class KnowledgeGraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class GrantDocumentAclRequest(BaseModel):
    """`POST /admin/documents/{id}/acl` body — grants one principal access
    to a document. To restrict a document that's currently open to every
    signed-in user, grant the specific `USER` principals that should keep
    access, then revoke its default `principal_type=role, principal_id=
    "authenticated"` row."""

    principal_type: DocumentAclPrincipalType
    principal_id: str = Field(min_length=1)


class DocumentAclResponse(BaseModel):
    id: str
    document_id: str
    principal_type: DocumentAclPrincipalType
    principal_id: str
    created_at: datetime


class DocumentAclListResponse(BaseModel):
    items: list[DocumentAclResponse]


class IngestionJobResponse(BaseModel):
    id: str
    document_id: str
    state: str
    error: str | None
    started_at: datetime
    finished_at: datetime | None


class CircuitBreakerSummary(BaseModel):
    """One model's circuit breaker snapshot for the `/admin` AI Gateway
    panel — mirrors `ai_gateway.circuit_breaker.BreakerDetail`."""

    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    state: str
    failure_count: int
    opened_at: datetime | None
    recovery_seconds: float
    retry_after_seconds: float | None


class CircuitBreakerListResponse(BaseModel):
    items: list[CircuitBreakerSummary]


class KVCacheEntrySummary(BaseModel):
    """One `ChatCacheStore` entry for the `/admin` KV Cache panel — `key` is
    the opaque content-hash cache key, `value_preview` the decoded cached
    reply."""

    key: str
    value_preview: str
    ttl_seconds: int | None


class KVCachePage(BaseModel):
    items: list[KVCacheEntrySummary]
    next_cursor: int


class SemanticCacheEntrySummary(BaseModel):
    """Row shape for the `/admin` Semantic Cache list — enough to browse
    without the full cached payload (`storages.SemanticCacheEntry`)."""

    id: str
    namespace: str
    question: str | None
    source_ref: str | None
    created_at: datetime
    payload_preview: str


class SemanticCacheEntryDetail(SemanticCacheEntrySummary):
    payload: dict


class SemanticCacheEntryPage(BaseModel):
    items: list[SemanticCacheEntrySummary]
    has_more: bool
    total: int


class EvalSuiteSummary(BaseModel):
    """A synced eval suite (`just sync-evals`) — lets `/admin` list what's
    runnable without importing Python."""

    id: str
    name: str
    description: str | None
    content_hash: str
    synced_at: datetime


class EvalCaseSummary(BaseModel):
    """One synced case within a suite — the `/admin` suite-detail view's
    case list, and what a `POST /admin/evals/runs` `case_ids` picks among."""

    id: str
    case_id: str
    task: str
    question: str
    expected_answer: str | None
    expected_tool: str | None
    expected_tool_domain: str | None
    criteria: list[str]
    case_type: str


class CriterionInfo(BaseModel):
    """Static metadata about one `evals.runner.Criterion` — what it checks,
    whether it's code-checked or judge-scored, and the minimum mean score
    `check_thresholds` holds it to. `GET /admin/evals/criteria` returns one
    of these per criterion in the fixed vocabulary, letting the case detail
    drawer explain a criterion name rather than showing a bare tag."""

    name: str
    case_type: str
    description: str | None
    threshold: float | None


class DatasetImportResponse(BaseModel):
    """Result of `POST /admin/datasets/import` — the newly created suite plus
    how many cases it now holds."""

    suite: EvalSuiteSummary
    imported_count: int


class PromptSummary(BaseModel):
    """A synced prompt (`just sync-prompts`) — lets `/admin` list every
    prompt without importing Python. `data/prompts/*.yaml` stays the
    runtime source of truth (ADR 0009); this is read-only, view-only."""

    id: str
    name: str
    description: str
    content_hash: str
    synced_at: datetime


class PromptDetail(PromptSummary):
    """Full prompt for the detail view — adds the prompt text the summary
    omits."""

    prompt: str


class PromptVersionSummary(BaseModel):
    """One archived version of a prompt — captured just before a
    content-changing `just sync-prompts` overwrote it. Read-only, like
    `PromptDetail`."""

    id: str
    description: str
    prompt: str
    content_hash: str
    synced_at: datetime
    archived_at: datetime


class ToolExemplarSummary(BaseModel):
    """One Layer-2 (tool) or Layer-1a (domain) retrieval exemplar — joined
    onto `ToolDetail`/`ToolDomainDetail` for the `/admin` detail drawer."""

    id: str
    exemplar_text: str


class ToolSummary(BaseModel):
    """A catalogued tool (`just sync-tools`) — the `/admin` Tools list row.
    Its definition (schema/description/exemplars) is read-only, sourced from
    `tools.TOOL_REGISTRY`; `enabled` is the one admin-owned field, toggled via
    `PATCH /admin/tools/{name}` and never touched by a re-sync."""

    id: int
    name: str
    domain_id: str
    description: str
    content_hash: str
    enabled: bool
    created_at: datetime
    updated_at: datetime


class ToolDetail(ToolSummary):
    """Full tool for the detail drawer — the schema/metadata the summary
    omits, plus its Layer-2 retrieval exemplars (`ai_tool_exemplars`, joined
    by `tool_name`)."""

    model_config = ConfigDict(protected_namespaces=())

    tool_schema: dict
    tool_metadata: dict
    exemplars: list[ToolExemplarSummary]


class ToolPage(BaseModel):
    items: list[ToolSummary]
    has_more: bool
    total: int


class UpdateToolRequest(BaseModel):
    """Body for `PATCH /admin/tools/{name}` — the only mutable field."""

    enabled: bool


class ToolDomainSummary(BaseModel):
    """A catalogued tool domain (`just sync-tools`) — the `/admin` Tool
    domains list row. `enabled` is admin-owned, toggled via `PATCH
    /admin/tool-domains/{domain_id}`."""

    id: str
    description: str
    catalog_hash: str
    enabled: bool
    created_at: datetime
    updated_at: datetime


class UpdateToolDomainRequest(BaseModel):
    """Body for `PATCH /admin/tool-domains/{domain_id}` — the only mutable
    field."""

    enabled: bool


class ToolDomainDetail(ToolDomainSummary):
    """Full domain for the detail drawer — its Layer-1a retrieval exemplars
    (`ai_tool_domain_exemplars`, joined by `domain_id`)."""

    exemplars: list[ToolExemplarSummary]


class EvalModelsResponse(BaseModel):
    """Selectable `"provider:model"` ids for the eval model-under-test
    dropdown — sourced from `ai_gateway` (`ai_gateway.settings.known_model_ids`),
    never a hardcoded model name in a business-domain package (`.claude/rules/architecture.md`)."""

    models: list[str]


class TriggerEvalRunRequest(BaseModel):
    """`POST /admin/evals/runs` body. `model`/`judge_model` pin the run to a
    specific `"provider:model"` (free-text — not required to be one of
    `EvalModelsResponse.models`, same as `EVAL_MODEL` today); omitted means
    the settings-driven chains. `case_ids` narrows to a subset of the
    suite's cases (by their `case_id`, not the DB row `id`); omitted runs
    the whole suite."""

    suite_id: str
    model: str | None = None
    judge_model: str | None = None
    case_ids: list[str] | None = None


class EvalRunSummary(BaseModel):
    """One run's status/aggregates — the `/admin` runs list row."""

    # `model`/`judge_model` collide with pydantic v2's protected `model_`
    # namespace; mirrors the DB column name rather than renaming the field.
    model_config = ConfigDict(protected_namespaces=())

    id: str
    suite_id: str
    # Denormalized from `EvalSuite.name` at read time (not stored on `EvalRun`
    # itself) so the `/admin` UI can show "golden-set" instead of the raw
    # suite id; `None` only if the suite was deleted after the run happened.
    suite_name: str | None
    triggered_by: int | None
    model: str | None
    judge_model: str | None
    case_ids: list[str] | None
    status: str
    passed_count: int | None
    total_count: int | None
    criterion_means: dict[str, float]
    started_at: datetime
    ended_at: datetime | None


class EvalCaseResultSummary(BaseModel):
    """One case's outcome within a run — the drill-down under
    `EvalRunDetail`. `passed` is `None` for a case that has started (its
    `session_id` is already set, letting a trace be opened) but hasn't
    finished yet — see `EvalCaseResult`'s docstring."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    run_id: str
    case_id: str
    session_id: str | None
    passed: bool | None
    scores: dict[str, float]
    provider: str | None
    model: str | None
    duration_ms: float | None
    notes: str | None


class EvalRunDetail(EvalRunSummary):
    """Full run detail: aggregates plus every case's individual result."""

    results: list[EvalCaseResultSummary]


class EvalRunPage(BaseModel):
    items: list[EvalRunSummary]
    has_more: bool
    total: int


class RetrievalEvalSuiteSummary(BaseModel):
    """One imported retrieval dataset — the `/admin` dataset picker row."""

    id: str
    name: str
    description: str | None
    case_count: int
    synced_at: datetime


class RetrievalEvalCaseSummary(BaseModel):
    """One labelled case within a retrieval dataset."""

    id: str
    case_id: str
    query: str
    relevant_chunk_ids: list[str]


class RetrievalDatasetImportResponse(BaseModel):
    suite: RetrievalEvalSuiteSummary
    imported_count: int


class RetrievalRunConfigSchema(BaseModel):
    """`POST /admin/retrieval-evals/runs`'s per-run retrieval overrides — the
    A/B knobs. Every field optional; omitted means "use the live setting". Mirrors
    `evals.retrieval.RetrievalRunConfig` (which is what actually applies them over
    `RagSettings`); kept as its own API model so the wire contract doesn't move
    when that internal model changes."""

    graph_retrieval_enabled: bool | None = None
    query_expansion_enabled: bool | None = None
    hyde_enabled: bool | None = None
    query_expansion_max_queries: int | None = Field(default=None, ge=0)
    retrieval_dense_limit: int | None = Field(default=None, ge=1)
    retrieval_sparse_limit: int | None = Field(default=None, ge=1)
    retrieval_rerank_top_k: int | None = Field(default=None, ge=1)
    graph_retrieval_entity_limit: int | None = Field(default=None, ge=1)
    graph_retrieval_hops: int | None = Field(default=None, ge=0)
    graph_retrieval_chunk_limit: int | None = Field(default=None, ge=1)


class TriggerRetrievalEvalRunRequest(BaseModel):
    """`POST /admin/retrieval-evals/runs` body. `case_ids` narrows to a subset
    (by `case_id`); omitted runs the whole dataset. `k_values` are the metric
    cutoffs (recall@k etc.); omitted uses the harness default."""

    suite_id: str
    case_ids: list[str] | None = None
    config: RetrievalRunConfigSchema = Field(default_factory=RetrievalRunConfigSchema)
    k_values: list[int] | None = None


class RetrievalEvalRunSummary(BaseModel):
    """One retrieval-eval run's status/aggregate — the `/admin` runs list row.
    `config` is the snapshot the run actually used, which is what makes two runs
    comparable."""

    id: str
    suite_id: str
    # Denormalized from `RetrievalEvalSuite.name` at read time; `None` only if
    # the dataset was deleted after the run happened.
    suite_name: str | None
    triggered_by: int | None
    case_ids: list[str] | None
    status: str
    config: dict
    k_values: list[int]
    aggregate: dict[str, float]
    scored_count: int | None
    skipped_count: int | None
    total_count: int | None
    started_at: datetime
    ended_at: datetime | None


class RetrievalEvalCaseResultSummary(BaseModel):
    """One case's retrieval outcome within a run — the per-case drill-down."""

    id: str
    run_id: str
    case_id: str
    query: str
    retrieved: list[str]
    metrics: dict[str, float]
    notes: str | None


class RetrievalEvalRunDetail(RetrievalEvalRunSummary):
    results: list[RetrievalEvalCaseResultSummary]


class RetrievalEvalRunPage(BaseModel):
    items: list[RetrievalEvalRunSummary]
    has_more: bool
    total: int


class EvalCaseStatusValue(StrEnum):
    """Derived per-case status shown in the test-case-first dashboard list."""

    NEVER_RUN = "NEVER_RUN"
    PASSED = "PASSED"
    FAILED = "FAILED"
    RUNNING = "RUNNING"


class EvalCaseStatusSummary(BaseModel):
    """One test case row in the case-first list — `EvalCaseSummary`'s
    identifying fields plus the derived status/last-run overlay computed by
    `GET /admin/evals/suites/{id}/case-statuses` from
    `EvalRunStore.case_statuses_for_suite`."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    case_id: str
    task: str
    question: str
    expected_tool: str | None
    criteria: list[str]
    case_type: str
    status: EvalCaseStatusValue
    last_run_id: str | None
    last_run_started_at: datetime | None
    last_passed: bool | None
    last_model: str | None


class EvalCaseStatusPage(BaseModel):
    items: list[EvalCaseStatusSummary]
    has_more: bool
    total: int


class EvalCaseHistoryEntry(BaseModel):
    """One run's outcome for a single case — a row in the per-case history
    drawer. `passed`/`scores`/`duration_ms`/`notes`/`session_id` are None for
    a still-RUNNING run that hasn't scored this case yet (a pending row, not
    yet a result)."""

    model_config = ConfigDict(protected_namespaces=())

    run_id: str
    run_status: str
    model: str | None
    judge_model: str | None
    started_at: datetime
    ended_at: datetime | None
    passed: bool | None
    scores: dict[str, float]
    duration_ms: float | None
    notes: str | None
    session_id: str | None


class EvalCaseHistoryResponse(BaseModel):
    case_id: str
    entries: list[EvalCaseHistoryEntry]


class SessionSummary(BaseModel):
    """One logical interaction (a chat turn, hint/solution request, or eval
    case run) — the `/admin` sessions list row."""

    id: str
    kind: str
    user_id: int | None
    thread_id: str | None
    request_id: str | None
    eval_run_id: str | None
    total_cost_usd: float | None
    total_tokens: int | None
    span_count: int
    started_at: datetime
    ended_at: datetime | None
    # Set once the archiver (ADR 0010) has exported+dropped this session's
    # day of `trace_spans`/`trace_scores`. `SessionDetail.spans`/`.scores`
    # are `[]` when this is set — there's nothing left in Postgres to query.
    archived_at: datetime | None = None
    archive_key: str | None = None


class SpanSummary(BaseModel):
    """One span within a session — a gateway call, a model attempt, a flow
    method, a tool execution, or a cache hit."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    session_id: str
    thread_id: str | None = None
    parent_id: str | None
    name: str
    kind: str
    model_id: str | None
    provider: str | None
    outcome: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    ttft_ms: float | None
    duration_ms: float | None
    error: str | None
    attributes: dict
    started_at: datetime


class ScoreSummary(BaseModel):
    """A deterministic or judge score attached to a session (optionally a
    specific span) — `cost_usd`, `tool_compliance`, `router_degraded`, or an
    eval criterion result."""

    id: str
    session_id: str
    span_id: str | None
    name: str
    data_type: str
    value_num: float | None
    value_str: str | None
    comment: str | None
    created_at: datetime


class SessionDetail(SessionSummary):
    """Full session detail: the summary plus every child span/score — the
    `/admin` session waterfall view."""

    spans: list[SpanSummary]
    scores: list[ScoreSummary]


class SessionPage(BaseModel):
    items: list[SessionSummary]
    has_more: bool
    total: int


class IngestionTraceResponse(BaseModel):
    """`GET /admin/documents/{id}/ingestion-trace` — the document's latest
    `IngestionJob` plus its full trace waterfall, if tracing was enabled
    for that run. Both `None` if the document has never been ingested;
    `session` alone `None` if the job predates this feature or tracing was
    disabled for that run — empty, not 404, same stance as
    `GET /documents/{id}/knowledge-graph`."""

    job: IngestionJobResponse | None
    session: SessionDetail | None


class SpanPage(BaseModel):
    """Flat, cross-session page of spans — Langfuse's "Tracing" table (one
    row per observation, not per trace/session)."""

    items: list[SpanSummary]
    has_more: bool


class DailyStatPoint(BaseModel):
    """One day's totals for the `/admin` dashboard's time series — either a
    pre-computed `daily_stats` row, or (for today) the same shape aggregated
    live from `trace_spans`/`trace_sessions`/`chat_thread_owners`."""

    date: str
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    total_threads_created: int
    total_sessions_created: int


class DashboardModelStat(BaseModel):
    """One `"provider:model"`'s token/cost/call breakdown, summed across the
    dashboard's selected date range. `success_calls`/`error_calls` count
    `MODEL_ATTEMPT` spans by `TraceSpan.outcome` (`"success"` vs.
    anything else)."""

    id: str
    provider: str | None
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    success_calls: int
    error_calls: int


class DashboardStatsResponse(BaseModel):
    """`/admin/stats` — chart 1's daily time series + range totals, and
    chart 2's per-model breakdown, for a `range_days`-day window ending
    today (UTC). `days` is oldest-first and always includes today, computed
    live since the nightly job hasn't rolled it up yet."""

    range_days: int
    days: list[DailyStatPoint]
    totals: DailyStatPoint
    models: list[DashboardModelStat]


# --- Experiments (A/B + canary), ADR 0014 -------------------------------------

MAX_EXPERIMENT_NAME_LENGTH = 120


class CreateExperimentRequest(BaseModel):
    """`POST /admin/experiments` — create a DRAFT experiment. `variants` and
    `guardrails` reuse the `experiments` typed shapes so their validation
    (weights > 0, threshold shapes) is shared with the engine. Concrete model
    ids inside a variant's `chat_model_chain` come from the admin (picked from
    `GET /admin/evals/models`), never from code."""

    name: str = Field(min_length=1, max_length=MAX_EXPERIMENT_NAME_LENGTH)
    kind: ExperimentKind = ExperimentKind.AB_TEST
    unit_scope: ExperimentUnitScope = ExperimentUnitScope.USER
    description: str | None = Field(default=None, max_length=2000)
    variants: list[Variant] = Field(min_length=2)
    guardrails: CanaryGuard = Field(default_factory=CanaryGuard)


class UpdateExperimentStatusRequest(BaseModel):
    status: ExperimentStatus


class ExperimentSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    name: str
    kind: ExperimentKind
    status: ExperimentStatus
    unit_scope: ExperimentUnitScope
    description: str | None
    created_at: datetime
    updated_at: datetime
    decided_at: datetime | None


class ExperimentDetail(ExperimentSummary):
    variants: list[Variant]
    guardrails: CanaryGuard


class ExperimentPage(BaseModel):
    items: list[ExperimentSummary]
    has_more: bool
    total: int


# --- Training data / feedback harvest, ADR 0015 -------------------------------


class TrainingExampleSummary(BaseModel):
    id: str
    source: str
    status: TrainingExampleStatus
    rating: FeedbackRating | None
    thread_id: str | None
    session_id: str | None
    tags: list[str]
    created_at: datetime
    updated_at: datetime


class TrainingExampleDetail(TrainingExampleSummary):
    prompt: str
    completion: str
    message_index: int | None
    meta: dict


class TrainingExamplePage(BaseModel):
    items: list[TrainingExampleSummary]
    has_more: bool
    total: int
    counts_by_status: dict[str, int]


class UpdateTrainingExampleRequest(BaseModel):
    status: TrainingExampleStatus


class HarvestResponse(BaseModel):
    """`POST /admin/training-data/harvest` — how many examples each source
    contributed on this run."""

    feedback: int
    eval: int


# --- Fine-tuning, ADR 0015 ----------------------------------------------------

MAX_FINETUNE_SUFFIX_LENGTH = 40


class CreateFineTuneJobRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    base_model: str = Field(min_length=1)
    suffix: str = Field(
        min_length=1, max_length=MAX_FINETUNE_SUFFIX_LENGTH, pattern=r"^[a-z0-9-]+$"
    )
    hyperparams: dict | None = None


class FineTuneJobSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    base_model: str
    suffix: str
    status: FineTuneJobStatus
    dataset_size: int
    result_model_id: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    ended_at: datetime | None


class FineTuneJobDetail(FineTuneJobSummary):
    training_file_key: str | None
    hyperparams: dict
    metrics: dict


class FineTuneJobPage(BaseModel):
    items: list[FineTuneJobSummary]
    has_more: bool
    total: int


# --- Drift detection, ADR 0016 ------------------------------------------------


class DriftReportSummary(BaseModel):
    date: str
    recent_window_days: int
    baseline_window_days: int
    any_breach: bool
    created_at: datetime
    updated_at: datetime


class DriftReportDetail(DriftReportSummary):
    metrics: list[dict]


class DriftReportPage(BaseModel):
    items: list[DriftReportSummary]
