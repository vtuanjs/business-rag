"""Request/response Pydantic models for the FastAPI surface (`api/app.py`) —
split out so route signatures and the service-layer logic that fills them in
(`api/service.py`) can both import the shapes without importing each other."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from examples.grades import GRADES
from examples.school import SchoolLevel
from storages import EscalationStatus

# Server-side backstop on free-text request bodies — the web UI enforces the
# same limits client-side, but that's only a UX nicety; these are what
# actually prevent an oversized/abusive payload from reaching a model call.
MAX_QUESTION_LENGTH = 8000
MAX_STUDENT_ATTEMPT_LENGTH = 8000
MAX_CHAT_MESSAGE_LENGTH = 8000
MAX_THREAD_TITLE_LENGTH = 200


class GradeSchoolFields(BaseModel):
    """Shared by every request that can carry a student's grade/school —
    `QuestionRequest` (hints/solution) and `ChatRequest`. `None` (the
    default for both) leaves few-shot retrieval unscoped, same as before
    this existed. `grade` is validated against `examples.grades.GRADES`,
    the single source of truth for valid labels/ordering; `school` is a
    plain enum since it carries no ordering of its own."""

    grade: str | None = None
    school: SchoolLevel | None = None

    @field_validator("grade")
    @classmethod
    def _grade_must_be_known(cls, value: str | None) -> str | None:
        if value is not None and value not in GRADES:
            raise ValueError(f"grade must be one of {GRADES}")
        return value


class QuestionRequest(GradeSchoolFields):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    student_attempt: str | None = Field(default=None, max_length=MAX_STUDENT_ATTEMPT_LENGTH)
    # Path returned by POST /files, e.g. "/files/<key>" — a photo of the
    # question, not of the student's attempt.
    image_path: str | None = None


class ChatRequest(GradeSchoolFields):
    message: str = Field(min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)
    thread_id: str | None = None
    # Path returned by POST /files, e.g. "/files/<key>".
    image_path: str | None = None


class RenameThreadRequest(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_THREAD_TITLE_LENGTH)


class ChatMessage(BaseModel):
    role: str
    content: str
    # True when an assistant reply came (in full or in part) from
    # `escalation_tools_agent` — a fallback reasoning model, not a verified
    # calculator tool (see `tutor_flow.NEED_VERIFIED_KEY`). Always False for
    # user messages.
    need_verified: bool = False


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


class EscalationSummary(BaseModel):
    """Row shape for the `/admin` escalation list — enough to triage without
    the full reply payload (`model_dump`ed from `storages.ToolEscalation`)."""

    id: str
    tool_domain: str
    source: str
    name: str | None
    status: EscalationStatus
    question: str
    created_at: datetime
    promoted_at: datetime | None


class EscalationDetail(EscalationSummary):
    """Full escalation for the detail page — adds the generated reply and the
    tracing/provenance fields the summary omits."""

    # `model_chain` collides with pydantic v2's protected `model_` namespace;
    # this row mirrors the DB column name rather than renaming the wire field.
    model_config = ConfigDict(protected_namespaces=())

    model_chain: list[str]
    thinking_budget_tokens: int
    reply_schema: str
    reply_payload: dict
    thread_id: str | None
    user_id: int | None
    request_id: str | None


class EscalationPage(BaseModel):
    items: list[EscalationSummary]
    has_more: bool
    total: int


class UpdateEscalationRequest(BaseModel):
    """Admin edit of a triaged escalation — both fields optional so the client
    can PATCH just the name or just the status."""

    name: str | None = None
    status: EscalationStatus | None = None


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


class FewShotExampleSummary(BaseModel):
    """A banked few-shot example (`just sync-examples`) — the `/admin`
    Few-shot examples list row. `has_hint`/`has_solution` flag which output
    columns are populated without shipping the (possibly large) payloads."""

    id: str
    key: str
    question: str
    has_hint: bool
    has_solution: bool
    content_hash: str
    created_at: datetime
    updated_at: datetime


class FewShotExampleDetail(FewShotExampleSummary):
    """Full example for the detail drawer — the hint/solution output
    payloads the summary omits."""

    hint_output: dict | None
    solution_output: dict | None


class FewShotExamplePage(BaseModel):
    items: list[FewShotExampleSummary]
    has_more: bool
    total: int


class EvalModelsResponse(BaseModel):
    """Selectable `"provider:model"` ids for the eval model-under-test
    dropdown — sourced from `ai_gateway` (`ai_gateway.settings.known_model_ids`),
    never a hardcoded model name in a tutor-domain package (`.claude/rules/architecture.md`)."""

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
