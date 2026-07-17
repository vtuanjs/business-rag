"""Admin-only REST surface for running golden-set evals (`evals`),
browsing OTel sessions/traces (`observability.otel`, ADR 0008),
browsing the synced prompt catalog (`prompts.catalog`, ADR 0009 — read-only,
`data/prompts/*.yaml` stays the runtime source of truth), and inspecting/
revoking the gateway's runtime state (circuit breakers, the Redis KV cache,
the Postgres semantic cache) from the dashboard. Every route is gated by
`auth.get_current_admin`, so only an `ADMIN` account reaches it; the web
`/admin` area (`web/src/app/admin`) is the primary client. Thin Depends-wiring
over `storages` Protocols (and, for circuit breakers, the `AIGateway`
singleton itself — same direct `ai_gateway.gateway.get_gateway()` call
`api.platform`'s `/health` already makes), same shape throughout `api` — no
business logic beyond mapping ORM rows/gateway state to the wire schemas and
translating the not-found / duplicate-name cases to HTTP.
"""

import json
from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response

from ai_gateway.circuit_breaker import BreakerDetail
from ai_gateway.gateway import get_gateway
from ai_gateway.settings import known_model_ids
from api.schemas import (
    ChunkPage,
    ChunkResponse,
    CircuitBreakerListResponse,
    CircuitBreakerSummary,
    CriterionInfo,
    DailyStatPoint,
    DashboardModelStat,
    DashboardStatsResponse,
    CreateExperimentRequest,
    CreateFineTuneJobRequest,
    DatasetImportResponse,
    DocumentAclListResponse,
    DocumentAclResponse,
    DriftReportDetail,
    DriftReportPage,
    DriftReportSummary,
    EvalCaseHistoryEntry,
    ExperimentDetail,
    ExperimentPage,
    ExperimentSummary,
    FineTuneJobDetail,
    FineTuneJobPage,
    FineTuneJobSummary,
    HarvestResponse,
    EvalCaseHistoryResponse,
    EvalCaseResultSummary,
    EvalCaseStatusPage,
    EvalCaseStatusSummary,
    EvalCaseStatusValue,
    EvalCaseSummary,
    EvalModelsResponse,
    EvalRunDetail,
    EvalRunPage,
    EvalRunSummary,
    EvalSuiteSummary,
    GrantDocumentAclRequest,
    IngestionJobResponse,
    IngestionTraceResponse,
    KVCacheEntrySummary,
    KVCachePage,
    PromptDetail,
    PromptSummary,
    PromptVersionSummary,
    RetrievalDatasetImportResponse,
    RetrievalEvalCaseResultSummary,
    RetrievalEvalCaseSummary,
    RetrievalEvalRunDetail,
    RetrievalEvalRunPage,
    RetrievalEvalRunSummary,
    RetrievalEvalSuiteSummary,
    ScoreSummary,
    SemanticCacheEntryDetail,
    SemanticCacheEntryPage,
    SemanticCacheEntrySummary,
    SessionDetail,
    SessionPage,
    SessionSummary,
    SpanPage,
    SpanSummary,
    ToolDetail,
    ToolDomainDetail,
    ToolDomainSummary,
    ToolExemplarSummary,
    ToolPage,
    ToolSummary,
    TrainingExampleDetail,
    TrainingExamplePage,
    TrainingExampleSummary,
    TriggerEvalRunRequest,
    TriggerRetrievalEvalRunRequest,
    UpdateExperimentStatusRequest,
    UpdateToolDomainRequest,
    UpdateToolRequest,
    UpdateTrainingExampleRequest,
)
from evals.catalog import GOLDEN_SET_SUITE_NAME, case_from_row, case_row
from evals.dataset_io import DatasetFormat, DatasetParseError, export_dataset, parse_dataset
from evals.retrieval import RetrievalEvalCase
from evals.retrieval_dataset_io import export_retrieval_dataset, parse_retrieval_dataset
from evals.retrieval_metrics import DEFAULT_K_VALUES
from evals.retrieval_tasks import (
    RetrievalEvalRunInput,
    reconcile_retrieval_eval_run,
    run_retrieval_eval_run_task,
)
from evals.runner import select_cases
from evals.tasks import EvalCaseInput, reconcile_eval_run, run_eval_case_task
from experiments.models import ExperimentResults
from experiments.service import experiment_results
from feedback.tasks import harvest_all
from finetune.jobs import create_finetune_job
from finetune.tasks import FineTuneJobInput, run_finetune_job_task
from auth import get_current_admin
from observability.alerts import send_alert
from observability.archive_query import query_archived_scores, query_archived_spans
from pkg.utils import naive_utcnow, uuid7
from storages import (
    ChatThreadStore,
    ChunkStore,
    CriteriaCatalogStore,
    DailyStatStore,
    DocumentStore,
    DriftReportStore,
    EmbeddingCacheStore,
    EvalCatalogStore,
    EvalRun,
    EvalRunStore,
    EvalSuite,
    Experiment,
    ExperimentStatus,
    ExperimentStore,
    FineTuneJobStore,
    IngestionJobStore,
    ObjectStore,
    PromptCatalogStore,
    RetrievalEvalCaseRow,
    RetrievalEvalCatalogStore,
    RetrievalEvalRun,
    RetrievalEvalRunStore,
    RetrievalEvalSuite,
    SemanticCacheEntry,
    SessionStore,
    SpanKind,
    ToolCatalogStore,
    ToolDomainCatalogStore,
    TraceSession,
    TraceSessionKind,
    TraceStore,
    TrainingExampleStatus,
    TrainingExampleStore,
    User,
    get_chat_cache_store,
    get_chat_thread_store,
    get_criteria_catalog_store_dep,
    get_daily_stat_store_dep,
    get_chunk_store_dep,
    get_document_store_dep,
    get_drift_report_store_dep,
    get_embedding_cache_store_dep,
    get_eval_catalog_store_dep,
    get_eval_run_store_dep,
    get_experiment_store_dep,
    get_finetune_job_store_dep,
    get_ingestion_job_store_dep,
    get_object_store,
    get_prompt_catalog_store_dep,
    get_retrieval_eval_catalog_store_dep,
    get_retrieval_eval_run_store_dep,
    get_session_store_dep,
    get_tool_catalog_store_dep,
    get_tool_domain_catalog_store_dep,
    get_trace_store_dep,
    get_training_example_store_dep,
)

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(get_current_admin)],
)

_SUITE_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Eval suite not found")
_GOLDEN_SET_PROTECTED = HTTPException(
    status.HTTP_400_BAD_REQUEST, detail=f"{GOLDEN_SET_SUITE_NAME!r} is code-sourced and read-only"
)
_PROMPT_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Prompt not found")
_RUN_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Eval run not found")
_SESSION_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Session not found")
_TOOL_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Tool not found")
_TOOL_DOMAIN_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Tool domain not found")
_BREAKER_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Circuit breaker not found")
_KV_CACHE_UNAVAILABLE = HTTPException(
    status.HTTP_503_SERVICE_UNAVAILABLE, detail="KV cache is not configured (REDIS_URL unset)"
)
_KV_ENTRY_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="KV cache entry not found")
_SEMANTIC_ENTRY_NOT_FOUND = HTTPException(
    status.HTTP_404_NOT_FOUND, detail="Semantic cache entry not found"
)
_DOCUMENT_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
_ACL_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="ACL grant not found")
_EXPERIMENT_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Experiment not found")
_TRAINING_EXAMPLE_NOT_FOUND = HTTPException(
    status.HTTP_404_NOT_FOUND, detail="Training example not found"
)
_FINETUNE_JOB_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Fine-tune job not found")
_DRIFT_REPORT_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Drift report not found")
_RETRIEVAL_SUITE_NOT_FOUND = HTTPException(
    status.HTTP_404_NOT_FOUND, detail="Retrieval dataset not found"
)
_RETRIEVAL_RUN_NOT_FOUND = HTTPException(
    status.HTTP_404_NOT_FOUND, detail="Retrieval eval run not found"
)

DEFAULT_EVAL_RUN_LIST_LIMIT = 20
DEFAULT_EVAL_CASE_LIST_LIMIT = 20
DEFAULT_SESSION_LIST_LIMIT = 20
DEFAULT_SPAN_LIST_LIMIT = 50
# Lower than the other list limits: a chunk row carries its full text, so a
# page of them is orders of magnitude heavier than a page of span/eval rows.
DEFAULT_CHUNK_LIST_LIMIT = 25
DEFAULT_TOOL_LIST_LIMIT = 50
DEFAULT_KV_CACHE_SCAN_COUNT = 20
DEFAULT_SEMANTIC_CACHE_LIST_LIMIT = 20
DEFAULT_EXPERIMENT_LIST_LIMIT = 20
DEFAULT_TRAINING_DATA_LIST_LIMIT = 50
DEFAULT_FINETUNE_LIST_LIMIT = 20
DEFAULT_DRIFT_LIST_LIMIT = 30

# Selectable windows for the `/admin` dashboard's `range` query param.
DASHBOARD_RANGE_DAYS: dict[str, int] = {"1d": 1, "7d": 7, "30d": 30}
# `SemanticCacheEntrySummary.payload_preview` truncation — admin browsing
# only, never round-tripped back into a cache read.
SEMANTIC_CACHE_PAYLOAD_PREVIEW_MAX_CHARS = 300


@router.get("/evals/suites", response_model=list[EvalSuiteSummary])
async def list_eval_suites(
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> list[EvalSuiteSummary]:
    rows = await store.list_suites()
    return [EvalSuiteSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/evals/suites/{suite_id}/cases", response_model=list[EvalCaseSummary])
async def list_eval_suite_cases(
    suite_id: str,
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> list[EvalCaseSummary]:
    suite = await store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await store.cases_for_suite(suite_id)
    return [EvalCaseSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/evals/criteria", response_model=list[CriterionInfo])
async def list_criteria(
    store: CriteriaCatalogStore = Depends(get_criteria_catalog_store_dep),
) -> list[CriterionInfo]:
    """Synced criteria catalog (`just sync-criteria`) — lets the case detail
    drawer explain what a criterion name (e.g. `tool_was_called`) actually
    checks, instead of showing a bare, unexplained tag."""
    rows = await store.list_criteria()
    return [
        CriterionInfo(
            name=row.id,
            case_type=row.case_type,
            description=row.description or None,
            threshold=row.threshold,
        )
        for row in rows
    ]


@router.post(
    "/datasets/import", response_model=DatasetImportResponse, status_code=status.HTTP_201_CREATED
)
async def import_dataset(
    name: str = Form(...),
    description: str | None = Form(None),
    dataset_format: DatasetFormat | None = Form(None, alias="format"),
    file: UploadFile = File(...),
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> DatasetImportResponse:
    """Create a new, DB-only eval suite from an uploaded YAML/CSV/JSON file
    of eval cases — the admin-facing counterpart of the code-sourced
    `golden-set` suite (`just sync-evals`). `golden-set` is a reserved name:
    an import can't collide with it, since that suite stays code/YAML-owned."""
    if name == GOLDEN_SET_SUITE_NAME:
        raise _GOLDEN_SET_PROTECTED
    existing = next((s for s in await store.list_suites() if s.name == name), None)
    if existing is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail=f"A dataset named {name!r} already exists"
        )
    fmt = dataset_format or _format_from_filename(file.filename)
    content = await file.read()
    try:
        cases = parse_dataset(content, fmt)
    except DatasetParseError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.errors) from exc
    suite = EvalSuite(
        id=uuid7(),
        name=name,
        description=description,
        content_hash=f"import:{uuid7()}",
        synced_at=naive_utcnow(),
    )
    case_rows = [case_row(case) for case in cases]
    await store.create_suite(suite, case_rows)
    return DatasetImportResponse(
        suite=EvalSuiteSummary.model_validate(suite, from_attributes=True),
        imported_count=len(case_rows),
    )


@router.get("/datasets/{suite_id}/export")
async def export_dataset_route(
    suite_id: str,
    dataset_format: DatasetFormat = Query(DatasetFormat.YAML, alias="format"),
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> Response:
    suite = await store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await store.cases_for_suite(suite_id)
    cases = [case_from_row(row) for row in rows]
    content = export_dataset(cases, dataset_format)
    media_types = {
        DatasetFormat.YAML: "application/yaml",
        DatasetFormat.CSV: "text/csv",
        DatasetFormat.JSON: "application/json",
    }
    filename = f"{suite.name}.{dataset_format.value}"
    return Response(
        content=content,
        media_type=media_types[dataset_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/datasets/{suite_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(
    suite_id: str,
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> None:
    suite = await store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    if suite.name == GOLDEN_SET_SUITE_NAME:
        raise _GOLDEN_SET_PROTECTED
    await store.delete_suite(suite_id)


def _format_from_filename(filename: str | None) -> DatasetFormat:
    suffix = (filename or "").rsplit(".", 1)[-1].lower()
    if suffix in ("yaml", "yml"):
        return DatasetFormat.YAML
    if suffix == "csv":
        return DatasetFormat.CSV
    if suffix == "json":
        return DatasetFormat.JSON
    raise HTTPException(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"Can't infer dataset format from filename {filename!r} — pass ?format= explicitly",
    )


@router.get("/prompts", response_model=list[PromptSummary])
async def list_prompts(
    store: PromptCatalogStore = Depends(get_prompt_catalog_store_dep),
) -> list[PromptSummary]:
    rows = await store.list_prompts()
    return [PromptSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/prompts/{name}", response_model=PromptDetail)
async def get_prompt(
    name: str,
    store: PromptCatalogStore = Depends(get_prompt_catalog_store_dep),
) -> PromptDetail:
    row = await store.get_prompt(name)
    if row is None:
        raise _PROMPT_NOT_FOUND
    return PromptDetail.model_validate(row, from_attributes=True)


@router.get("/prompts/{name}/versions", response_model=list[PromptVersionSummary])
async def list_prompt_versions(
    name: str,
    store: PromptCatalogStore = Depends(get_prompt_catalog_store_dep),
) -> list[PromptVersionSummary]:
    if await store.get_prompt(name) is None:
        raise _PROMPT_NOT_FOUND
    rows = await store.list_versions(name)
    return [PromptVersionSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/tools", response_model=ToolPage)
async def list_tools(
    domain_id: str | None = Query(None),
    search: str | None = Query(None),
    limit: int = Query(DEFAULT_TOOL_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    store: ToolCatalogStore = Depends(get_tool_catalog_store_dep),
) -> ToolPage:
    rows, has_more, total = await store.list_tools(
        domain_id=domain_id, search=search, limit=limit, offset=offset
    )
    items = [ToolSummary.model_validate(row, from_attributes=True) for row in rows]
    return ToolPage(items=items, has_more=has_more, total=total)


@router.get("/tools/{name}", response_model=ToolDetail)
async def get_tool(
    name: str,
    store: ToolCatalogStore = Depends(get_tool_catalog_store_dep),
) -> ToolDetail:
    row = await store.get_tool(name)
    if row is None:
        raise _TOOL_NOT_FOUND
    exemplars = await store.exemplars_for_tool(name)
    return ToolDetail(
        **ToolSummary.model_validate(row, from_attributes=True).model_dump(),
        tool_schema=row.tool_schema,
        tool_metadata=row.tool_metadata,
        exemplars=[ToolExemplarSummary.model_validate(e, from_attributes=True) for e in exemplars],
    )


@router.patch("/tools/{name}", response_model=ToolDetail)
async def update_tool(
    name: str,
    body: UpdateToolRequest,
    store: ToolCatalogStore = Depends(get_tool_catalog_store_dep),
) -> ToolDetail:
    row = await store.set_enabled(name, body.enabled)
    if row is None:
        raise _TOOL_NOT_FOUND
    exemplars = await store.exemplars_for_tool(name)
    return ToolDetail(
        **ToolSummary.model_validate(row, from_attributes=True).model_dump(),
        tool_schema=row.tool_schema,
        tool_metadata=row.tool_metadata,
        exemplars=[ToolExemplarSummary.model_validate(e, from_attributes=True) for e in exemplars],
    )


@router.get("/tool-domains", response_model=list[ToolDomainSummary])
async def list_tool_domains(
    store: ToolDomainCatalogStore = Depends(get_tool_domain_catalog_store_dep),
) -> list[ToolDomainSummary]:
    rows = await store.list_domains()
    return [ToolDomainSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/tool-domains/{domain_id}", response_model=ToolDomainDetail)
async def get_tool_domain(
    domain_id: str,
    store: ToolDomainCatalogStore = Depends(get_tool_domain_catalog_store_dep),
) -> ToolDomainDetail:
    row = await store.get_domain(domain_id)
    if row is None:
        raise _TOOL_DOMAIN_NOT_FOUND
    exemplars = await store.exemplars_for_domain(domain_id)
    return ToolDomainDetail(
        **ToolDomainSummary.model_validate(row, from_attributes=True).model_dump(),
        exemplars=[ToolExemplarSummary.model_validate(e, from_attributes=True) for e in exemplars],
    )


@router.patch("/tool-domains/{domain_id}", response_model=ToolDomainDetail)
async def update_tool_domain(
    domain_id: str,
    body: UpdateToolDomainRequest,
    store: ToolDomainCatalogStore = Depends(get_tool_domain_catalog_store_dep),
) -> ToolDomainDetail:
    row = await store.set_enabled(domain_id, body.enabled)
    if row is None:
        raise _TOOL_DOMAIN_NOT_FOUND
    exemplars = await store.exemplars_for_domain(domain_id)
    return ToolDomainDetail(
        **ToolDomainSummary.model_validate(row, from_attributes=True).model_dump(),
        exemplars=[ToolExemplarSummary.model_validate(e, from_attributes=True) for e in exemplars],
    )


@router.get("/evals/models", response_model=EvalModelsResponse)
async def list_eval_models() -> EvalModelsResponse:
    return EvalModelsResponse(models=known_model_ids())


@router.post("/evals/runs", response_model=EvalRunSummary, status_code=status.HTTP_202_ACCEPTED)
async def trigger_eval_run(
    body: TriggerEvalRunRequest,
    current_admin: User = Depends(get_current_admin),
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunSummary:
    suite = await catalog_store.get_suite(body.suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await catalog_store.cases_for_suite(body.suite_id)
    cases = [case_from_row(row) for row in rows]
    if body.case_ids:
        try:
            cases = select_cases(cases, ",".join(body.case_ids))
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not cases:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Suite has no cases to run")

    run = await run_store.create_run(
        EvalRun(
            id=uuid7(),
            suite_id=body.suite_id,
            triggered_by=current_admin.id,
            model=body.model,
            judge_model=body.judge_model,
            case_ids=list(body.case_ids) if body.case_ids else None,
            status="RUNNING",
            started_at=naive_utcnow(),
        )
    )
    # One Hatchet task per case (not one task for the whole run) — durably
    # queued on the engine, executed by the worker embedded in this process;
    # see `evals.tasks` for why this is what makes a crash mid-run cost at
    # most the case in flight rather than the entire batch, and why this
    # fan-out is deliberately exempt from the chat task's rate limit.
    for case in cases:
        await run_eval_case_task.aio_run_no_wait(
            EvalCaseInput(
                run_id=run.id,
                total_count=len(cases),
                case_payload=case.model_dump_json(),
                model=body.model,
                judge_model=body.judge_model,
            )
        )
    return _to_run_summary(run, suite.name)


def _to_run_summary(run: EvalRun, suite_name: str | None) -> EvalRunSummary:
    return EvalRunSummary(
        id=run.id,
        suite_id=run.suite_id,
        suite_name=suite_name,
        triggered_by=run.triggered_by,
        model=run.model,
        judge_model=run.judge_model,
        case_ids=run.case_ids,
        status=run.status,
        passed_count=run.passed_count,
        total_count=run.total_count,
        criterion_means=run.criterion_means,
        started_at=run.started_at,
        ended_at=run.ended_at,
    )


@router.get("/evals/runs", response_model=EvalRunPage)
async def list_eval_runs(
    suite_id: str | None = Query(None),
    limit: int = Query(DEFAULT_EVAL_RUN_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunPage:
    rows, has_more, total = await store.list_runs_with_suite_name(
        suite_id=suite_id, limit=limit, offset=offset
    )
    items = [_to_run_summary(run, suite_name) for run, suite_name in rows]
    return EvalRunPage(items=items, has_more=has_more, total=total)


@router.get("/evals/runs/{run_id}", response_model=EvalRunDetail)
async def get_eval_run(
    run_id: str,
    store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunDetail:
    row = await store.get_run_with_suite_name(run_id)
    if row is None:
        raise _RUN_NOT_FOUND
    run, suite_name = row
    results = await store.results_for_run(run_id)
    return EvalRunDetail(
        **_to_run_summary(run, suite_name).model_dump(),
        results=[EvalCaseResultSummary.model_validate(r, from_attributes=True) for r in results],
    )


@router.post("/evals/runs/{run_id}/reconcile", response_model=EvalRunSummary)
async def reconcile_eval_run_endpoint(
    run_id: str,
    store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunSummary:
    """Manual stopgap for a run stuck in RUNNING (e.g. its worker/broker
    never came back and the periodic sweep in `evals.tasks` hasn't caught it
    yet): resubmits whatever cases are still missing a result, regardless of
    the run's age. No-op (but still 200) if the run is missing a result for
    zero cases or isn't RUNNING."""
    run = await store.get_run(run_id)
    if run is None:
        raise _RUN_NOT_FOUND
    await reconcile_eval_run(run_id)
    refreshed = await store.get_run_with_suite_name(run_id)
    assert refreshed is not None
    return _to_run_summary(*refreshed)


@router.get("/evals/suites/{suite_id}/case-statuses", response_model=EvalCaseStatusPage)
async def list_eval_case_statuses(
    suite_id: str,
    limit: int = Query(DEFAULT_EVAL_CASE_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalCaseStatusPage:
    suite = await catalog_store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await catalog_store.cases_for_suite(suite_id)
    total = len(rows)
    page_rows = rows[offset : offset + limit]
    has_more = offset + limit < total
    # Status is derived from every run of the suite regardless of which page
    # of cases is being rendered — cheap enough at golden-set scale, and
    # keeps the store method's shape (whole-suite) simple.
    statuses = await run_store.case_statuses_for_suite(suite_id)

    items = []
    for row in page_rows:
        entry = statuses.by_case_id.get(row.case_id)
        last_result_at = entry.latest_run.started_at if entry is not None else None
        # A covering RUNNING run only makes this case "in progress" if it
        # started after the case's own latest result — otherwise that run
        # has already been superseded by a fresher completed rerun and
        # shouldn't override it (see SuiteCaseStatuses's docstring).
        in_progress = (
            statuses.universal_running_since is not None
            and (last_result_at is None or last_result_at < statuses.universal_running_since)
        ) or (
            row.case_id in statuses.running_case_started_at
            and (
                last_result_at is None
                or last_result_at < statuses.running_case_started_at[row.case_id]
            )
        )
        if entry is None:
            status_value = (
                EvalCaseStatusValue.RUNNING if in_progress else EvalCaseStatusValue.NEVER_RUN
            )
            last_run_id = last_run_started_at = last_passed = last_model = None
        else:
            status_value = (
                EvalCaseStatusValue.RUNNING
                if in_progress
                else EvalCaseStatusValue.PASSED
                if entry.latest_result.passed
                else EvalCaseStatusValue.FAILED
            )
            last_run_id = entry.latest_run.id
            last_run_started_at = entry.latest_run.started_at
            last_passed = entry.latest_result.passed
            last_model = entry.latest_result.model
        items.append(
            EvalCaseStatusSummary(
                id=row.id,
                case_id=row.case_id,
                task=row.task,
                question=row.question,
                expected_tool=row.expected_tool,
                criteria=row.criteria,
                case_type=row.case_type,
                status=status_value,
                last_run_id=last_run_id,
                last_run_started_at=last_run_started_at,
                last_passed=last_passed,
                last_model=last_model,
            )
        )
    return EvalCaseStatusPage(items=items, has_more=has_more, total=total)


@router.get(
    "/evals/suites/{suite_id}/cases/{case_id}/history", response_model=EvalCaseHistoryResponse
)
async def get_eval_case_history(
    suite_id: str,
    case_id: str,
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalCaseHistoryResponse:
    suite = await catalog_store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    pairs = await run_store.history_for_case(suite_id, case_id)
    entries = [
        EvalCaseHistoryEntry(
            run_id=run.id,
            run_status=run.status,
            model=run.model,
            judge_model=run.judge_model,
            started_at=run.started_at,
            ended_at=run.ended_at,
            passed=result.passed if result else None,
            scores=result.scores if result else {},
            duration_ms=result.duration_ms if result else None,
            notes=result.notes if result else None,
            session_id=result.session_id if result else None,
        )
        for run, result in pairs
    ]
    return EvalCaseHistoryResponse(case_id=case_id, entries=entries)


def _merge_model_stats(rows: list[dict]) -> list[DashboardModelStat]:
    """Sums per-`"provider:model"` breakdowns (each shaped like
    `TraceStore.aggregate_tokens_for_range`'s `models` list / `DailyStat.models`,
    all `{"id", "provider", "model", "input_tokens", "output_tokens",
    "cost_usd", "success_calls", "error_calls"}`) across every day in the
    dashboard's range, keyed on `id` — the same model can appear once per
    historical day plus once for today. `.get(..., 0)` on the call counts
    tolerates pre-existing `daily_stats` rows computed before those two keys
    existed."""
    merged: dict[str, DashboardModelStat] = {}
    for row in rows:
        model_id = row["id"]
        existing = merged.get(model_id)
        if existing is None:
            merged[model_id] = DashboardModelStat(
                id=model_id,
                provider=row.get("provider"),
                model=row.get("model", model_id),
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                cost_usd=row["cost_usd"],
                success_calls=row.get("success_calls", 0),
                error_calls=row.get("error_calls", 0),
            )
        else:
            existing.input_tokens += row["input_tokens"]
            existing.output_tokens += row["output_tokens"]
            existing.cost_usd += row["cost_usd"]
            existing.success_calls += row.get("success_calls", 0)
            existing.error_calls += row.get("error_calls", 0)
    return sorted(merged.values(), key=lambda m: m.cost_usd, reverse=True)


@router.get("/stats", response_model=DashboardStatsResponse)
async def get_dashboard_stats(
    time_range: Literal["1d", "7d", "30d"] = Query("7d", alias="range"),
    daily_stat_store: DailyStatStore = Depends(get_daily_stat_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
    session_store: SessionStore = Depends(get_session_store_dep),
    thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> DashboardStatsResponse:
    """Chart 1 (daily totals — threads/sessions/tokens/cost) + chart 2
    (per-`"provider:model"` breakdown) for the trailing `range_days` window
    ending today (UTC). Historical days are read pre-computed from
    `daily_stats`; today has no row yet (the nightly job only rolls up a day
    once it's over), so it's aggregated live from `trace_spans`/
    `trace_sessions`/`chat_thread_owners` for `[00:00 today, now)` and
    unioned onto the historical rows."""
    range_days = DASHBOARD_RANGE_DAYS[time_range]
    now = naive_utcnow()
    today = now.date()
    today_start = datetime.combine(today, datetime.min.time())

    historical: list = []
    if range_days > 1:
        start_day = today - timedelta(days=range_days - 1)
        end_day = today - timedelta(days=1)
        historical = await daily_stat_store.list_range(
            start_day.strftime("%Y%m%d"), end_day.strftime("%Y%m%d")
        )

    today_tokens = await trace_store.aggregate_tokens_for_range(
        started_after=today_start, started_before=now
    )
    today_sessions = await session_store.count_created_between(
        started_after=today_start, started_before=now
    )
    today_threads = await thread_store.count_created_between(
        created_after=today_start, created_before=now
    )

    # Zero-fill every day in the window, not just the ones with a row —
    # `daily_stats` has no row for a day with zero activity, and the chart's
    # x-axis needs a contiguous, gap-free series.
    by_date = {row.date: row for row in historical}
    points = []
    for offset in range(range_days - 1, 0, -1):
        day_str = (today - timedelta(days=offset)).strftime("%Y%m%d")
        row = by_date.get(day_str)
        points.append(
            DailyStatPoint(
                date=day_str,
                total_input_tokens=row.total_input_tokens if row else 0,
                total_output_tokens=row.total_output_tokens if row else 0,
                total_cost_usd=row.total_cost_usd if row else 0.0,
                total_threads_created=row.total_threads_created if row else 0,
                total_sessions_created=row.total_sessions_created if row else 0,
            )
        )
    points.append(
        DailyStatPoint(
            date=today.strftime("%Y%m%d"),
            total_input_tokens=today_tokens["total_input_tokens"],
            total_output_tokens=today_tokens["total_output_tokens"],
            total_cost_usd=today_tokens["total_cost_usd"],
            total_threads_created=today_threads,
            total_sessions_created=today_sessions,
        )
    )

    totals = DailyStatPoint(
        date=today.strftime("%Y%m%d"),
        total_input_tokens=sum(p.total_input_tokens for p in points),
        total_output_tokens=sum(p.total_output_tokens for p in points),
        total_cost_usd=sum(p.total_cost_usd for p in points),
        total_threads_created=sum(p.total_threads_created for p in points),
        total_sessions_created=sum(p.total_sessions_created for p in points),
    )

    model_rows = [m for row in historical for m in row.models]
    model_rows.extend(today_tokens["models"])
    models = _merge_model_stats(model_rows)

    return DashboardStatsResponse(range_days=range_days, days=points, totals=totals, models=models)


def _with_aggregate(summary: SessionSummary, aggregate: dict | None) -> SessionSummary:
    """Overlay real span/cost/token totals (computed live from `trace_spans`)
    onto a `SessionSummary` built from `TraceSession`'s own roll-up columns,
    which are always `None`/`0` — see `TraceStore.aggregate_for_sessions`."""
    if aggregate is None:
        return summary.model_copy(update={"span_count": 0})
    return summary.model_copy(update=aggregate)


@router.get("/sessions", response_model=SessionPage)
async def list_sessions(
    kind: TraceSessionKind | None = Query(None),
    user_id: int | None = Query(None),
    thread_id: str | None = Query(None),
    limit: int = Query(DEFAULT_SESSION_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session_store: SessionStore = Depends(get_session_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
) -> SessionPage:
    rows, has_more, total = await session_store.list(
        kind=kind,
        user_id=user_id,
        thread_id=thread_id,
        limit=limit,
        offset=offset,
    )
    aggregates = await trace_store.aggregate_for_sessions([row.id for row in rows])
    items = [
        _with_aggregate(
            SessionSummary.model_validate(row, from_attributes=True),
            aggregates.get(row.id),
        )
        for row in rows
    ]
    return SessionPage(items=items, has_more=has_more, total=total)


def _str_or_none(row: dict, key: str) -> str | None:
    value = row.get(key)
    return value if value not in (None, "") else None


def _span_summary_from_archive_row(row: dict, *, thread_id: str | None) -> SpanSummary:
    attributes = row.get("attributes")
    return SpanSummary(
        id=row["id"],
        session_id=row["session_id"],
        thread_id=thread_id,
        parent_id=_str_or_none(row, "parent_id"),
        name=row["name"],
        kind=row["kind"],
        model_id=_str_or_none(row, "model_id"),
        provider=_str_or_none(row, "provider"),
        outcome=_str_or_none(row, "outcome"),
        input_tokens=int(row["input_tokens"]) if _str_or_none(row, "input_tokens") else None,
        output_tokens=int(row["output_tokens"]) if _str_or_none(row, "output_tokens") else None,
        cost_usd=float(row["cost_usd"]) if _str_or_none(row, "cost_usd") else None,
        ttft_ms=float(row["ttft_ms"]) if _str_or_none(row, "ttft_ms") else None,
        duration_ms=float(row["duration_ms"]) if _str_or_none(row, "duration_ms") else None,
        error=_str_or_none(row, "error"),
        attributes=json.loads(attributes) if attributes else {},
        started_at=row["started_at"],
    )


def _score_summary_from_archive_row(row: dict) -> ScoreSummary:
    return ScoreSummary(
        id=row["id"],
        session_id=row["session_id"],
        span_id=_str_or_none(row, "span_id"),
        name=row["name"],
        data_type=row["data_type"],
        value_num=float(row["value_num"]) if _str_or_none(row, "value_num") else None,
        value_str=_str_or_none(row, "value_str"),
        comment=_str_or_none(row, "comment"),
        created_at=row["created_at"],
    )


async def session_detail_for(
    session: TraceSession, trace_store: TraceStore, object_store: ObjectStore
) -> SessionDetail:
    """Builds the full span/score waterfall for an already-looked-up
    session — shared by `GET /sessions/{id}` and
    `GET /documents/{id}/ingestion-trace`, which both resolve to a
    `TraceSession` row through different lookup paths but render it
    identically."""
    session_id = session.id
    base_summary = SessionSummary.model_validate(session, from_attributes=True)

    if session.archived_at is not None:
        # Its trace_spans/trace_scores partition was already exported+
        # dropped (ADR 0010) — read the session's rows back out of the
        # day's Parquet archive in RustFS via DuckDB instead.
        span_rows = (
            await query_archived_spans(object_store, session.archive_key, session_id)
            if session.archive_key
            else []
        )
        score_rows = (
            await query_archived_scores(object_store, session.archive_key, session_id)
            if session.archive_key
            else []
        )
        return SessionDetail(
            **base_summary.model_dump(),
            spans=[
                _span_summary_from_archive_row(row, thread_id=session.thread_id)
                for row in span_rows
            ],
            scores=[_score_summary_from_archive_row(row) for row in score_rows],
        )

    spans = await trace_store.spans_for_session(session_id)
    scores = await trace_store.scores_for_session(session_id)
    aggregates = await trace_store.aggregate_for_sessions([session_id])
    summary = _with_aggregate(base_summary, aggregates.get(session_id))
    return SessionDetail(
        **summary.model_dump(),
        spans=[
            SpanSummary.model_validate(row, from_attributes=True).model_copy(
                update={"thread_id": session.thread_id}
            )
            for row in spans
        ],
        scores=[ScoreSummary.model_validate(row, from_attributes=True) for row in scores],
    )


@router.get("/sessions/{session_id}", response_model=SessionDetail)
async def get_session_detail(
    session_id: str,
    session_store: SessionStore = Depends(get_session_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
    object_store: ObjectStore = Depends(get_object_store),
) -> SessionDetail:
    session = await session_store.get(session_id)
    if session is None:
        raise _SESSION_NOT_FOUND
    return await session_detail_for(session, trace_store, object_store)


@router.get("/documents/{document_id}/ingestion-trace", response_model=IngestionTraceResponse)
async def get_document_ingestion_trace(
    document_id: str,
    ingestion_job_store: IngestionJobStore = Depends(get_ingestion_job_store_dep),
    session_store: SessionStore = Depends(get_session_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
    object_store: ObjectStore = Depends(get_object_store),
) -> IngestionTraceResponse:
    """The trace for a document's latest (re)ingestion run, resolved via
    `IngestionJob.trace_session_id` — empty, not 404, for a document never
    ingested or whose run predates this feature/had tracing disabled."""
    job = await ingestion_job_store.get_latest_for_document(document_id)
    if job is None:
        return IngestionTraceResponse(job=None, session=None)
    job_response = IngestionJobResponse(
        id=job.id,
        document_id=job.document_id,
        state=job.state,
        error=job.error,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )
    if job.trace_session_id is None:
        return IngestionTraceResponse(job=job_response, session=None)
    session = await session_store.get(job.trace_session_id)
    if session is None:
        return IngestionTraceResponse(job=job_response, session=None)
    detail = await session_detail_for(session, trace_store, object_store)
    return IngestionTraceResponse(job=job_response, session=detail)


@router.get("/documents/{document_id}/chunks", response_model=ChunkPage)
async def list_document_chunks(
    document_id: str,
    document_file_id: str | None = Query(None),
    limit: int = Query(DEFAULT_CHUNK_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    document_store: DocumentStore = Depends(get_document_store_dep),
    chunk_store: ChunkStore = Depends(get_chunk_store_dep),
) -> ChunkPage:
    """A document's chunks as actually indexed — what the chunker produced,
    the `context_header` the enrich pass wrote, and whether each chunk
    embedded. The inspection surface for "why did this answer retrieve
    that?".

    Read-only, deliberately (ADR 0019): a chunk is derived from its file and
    is deleted/recreated wholesale on every re-ingest, so an edit here would
    be silently discarded by the next sync — and editing `text` without
    re-embedding would desync sparse (a generated `tsv` column) from dense
    (an ORM-written vector), corrupting retrieval with nothing raised.
    Corrections go upstream to the file."""
    document = await document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
    chunks, total = await chunk_store.list_for_document(
        document_id, document_file_id=document_file_id, limit=limit, offset=offset
    )
    return ChunkPage(
        items=[
            ChunkResponse(
                id=chunk.id,
                document_id=chunk.document_id,
                document_file_id=chunk.document_file_id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                context_header=chunk.context_header,
                page_no=chunk.page_no,
                section_path=chunk.section_path,
                figure_key=chunk.figure_key,
                embedding_present=chunk.embedding is not None,
                created_at=chunk.created_at,
            )
            for chunk in chunks
        ],
        total=total,
    )


def _acl_response(acl) -> DocumentAclResponse:
    return DocumentAclResponse(
        id=acl.id,
        document_id=acl.document_id,
        principal_type=acl.principal_type,
        principal_id=acl.principal_id,
        created_at=acl.created_at,
    )


@router.get("/documents/{document_id}/acl", response_model=DocumentAclListResponse)
async def list_document_acl(
    document_id: str,
    document_store: DocumentStore = Depends(get_document_store_dep),
) -> DocumentAclListResponse:
    """Every principal currently granted access to a document — a document
    with an empty list here is only reachable by internal/unscoped callers
    (see `DocumentAcl`'s docstring)."""
    if await document_store.get(document_id) is None:
        raise _DOCUMENT_NOT_FOUND
    rows = await document_store.list_acl(document_id)
    return DocumentAclListResponse(items=[_acl_response(row) for row in rows])


@router.post(
    "/documents/{document_id}/acl",
    response_model=DocumentAclResponse,
    status_code=status.HTTP_201_CREATED,
)
async def grant_document_acl(
    document_id: str,
    body: GrantDocumentAclRequest,
    document_store: DocumentStore = Depends(get_document_store_dep),
) -> DocumentAclResponse:
    """Grants one principal access to a document. To actually restrict a
    document that's currently open to every signed-in user (its default
    `role:authenticated` grant, from `ingestion.jobs.
    ensure_document_container`), grant the specific users that should keep
    access first, then revoke that default grant."""
    if await document_store.get(document_id) is None:
        raise _DOCUMENT_NOT_FOUND
    acl = await document_store.grant_acl(
        document_id, principal_type=body.principal_type, principal_id=body.principal_id
    )
    return _acl_response(acl)


@router.delete("/documents/{document_id}/acl/{acl_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_document_acl(
    document_id: str,
    acl_id: str,
    document_store: DocumentStore = Depends(get_document_store_dep),
) -> None:
    if await document_store.get(document_id) is None:
        raise _DOCUMENT_NOT_FOUND
    rows = await document_store.list_acl(document_id)
    if not any(row.id == acl_id for row in rows):
        raise _ACL_NOT_FOUND
    await document_store.revoke_acl(acl_id)


@router.get("/spans", response_model=SpanPage)
async def list_spans(
    kind: SpanKind | None = Query(None),
    limit: int = Query(DEFAULT_SPAN_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    trace_store: TraceStore = Depends(get_trace_store_dep),
) -> SpanPage:
    """Flat, cross-session observation list — Langfuse's "Tracing" table.
    One row per span (chat_reply, tool_call, a model attempt, ...), not per
    trace/session; `SpanSummary.session_id` links a row back to its trace
    (`GET /admin/sessions/{id}`)."""
    rows, has_more = await trace_store.list_spans(kind=kind, limit=limit, offset=offset)
    thread_ids = await trace_store.thread_ids_for_sessions([row.session_id for row in rows])
    items = [
        SpanSummary.model_validate(row, from_attributes=True).model_copy(
            update={"thread_id": thread_ids.get(row.session_id)}
        )
        for row in rows
    ]
    return SpanPage(items=items, has_more=has_more)


CIRCUIT_BREAKER_ALERT_STATE = "open"
"""`ai_gateway.circuit_breaker.CircuitState.OPEN.value` inlined rather than
imported — `api.admin` already imports `ai_gateway.gateway`/`ai_gateway.
settings` (see above), so importing the enum itself would be fine too, but
`breaker_details()` already hands back `state` as this plain string, so
there's no enum to import at this call site without reaching into a second
module just for one comparison."""

# Model ids this process has already alerted on for their *current* OPEN
# spell, so a dashboard poll only pages once per trip rather than once per
# `GET /admin/ai-gateway/circuit-breakers` request while a breaker sits
# open. In-memory only (like the breaker state itself absent Redis-backed
# persistence) — a process restart re-alerts on a still-open breaker once,
# which is the safe direction to be wrong in for a paging signal.
_alerted_open_breakers: set[str] = set()


def _alert_on_breaker_transitions(details: list[BreakerDetail]) -> None:
    """Fire `circuit_breaker_open` for any model newly seen OPEN since the
    last poll, and clear the memory for any model that has recovered — so a
    flapping breaker can page again on its next trip."""
    currently_open = {d.model_id for d in details if d.state == CIRCUIT_BREAKER_ALERT_STATE}
    newly_open = currently_open - _alerted_open_breakers
    for detail in details:
        if detail.model_id in newly_open:
            send_alert(
                "circuit_breaker_open",
                {
                    "model_id": detail.model_id,
                    "failure_count": detail.failure_count,
                    "recovery_seconds": detail.recovery_seconds,
                },
            )
    _alerted_open_breakers.intersection_update(currently_open)
    _alerted_open_breakers.update(newly_open)


@router.get("/ai-gateway/circuit-breakers", response_model=CircuitBreakerListResponse)
async def list_circuit_breakers() -> CircuitBreakerListResponse:
    details = await get_gateway().breaker_details(known_model_ids())
    _alert_on_breaker_transitions(details)
    items = [
        CircuitBreakerSummary(
            model_id=detail.model_id,
            state=detail.state,
            failure_count=detail.failure_count,
            opened_at=datetime.fromtimestamp(detail.opened_at) if detail.opened_at else None,
            recovery_seconds=detail.recovery_seconds,
            retry_after_seconds=detail.retry_after_seconds,
        )
        for detail in details
    ]
    return CircuitBreakerListResponse(items=items)


@router.post(
    "/ai-gateway/circuit-breakers/{model_id:path}/reset", status_code=status.HTTP_204_NO_CONTENT
)
async def reset_circuit_breaker(model_id: str) -> None:
    reset = await get_gateway().reset_breaker(model_id)
    if not reset:
        raise _BREAKER_NOT_FOUND


@router.get("/ai-gateway/kv-cache", response_model=KVCachePage)
async def list_kv_cache_entries(
    cursor: int = Query(0, ge=0),
    count: int = Query(DEFAULT_KV_CACHE_SCAN_COUNT, ge=1, le=200),
) -> KVCachePage:
    store = get_chat_cache_store()
    if store is None:
        raise _KV_CACHE_UNAVAILABLE
    entries, next_cursor = await store.list_entries(cursor=cursor, count=count)
    items = [
        KVCacheEntrySummary(key=e.key, value_preview=e.value_preview, ttl_seconds=e.ttl_seconds)
        for e in entries
    ]
    return KVCachePage(items=items, next_cursor=next_cursor)


@router.delete("/ai-gateway/kv-cache/{key}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_kv_cache_entry(key: str) -> None:
    store = get_chat_cache_store()
    if store is None:
        raise _KV_CACHE_UNAVAILABLE
    deleted = await store.delete_entry(key)
    if not deleted:
        raise _KV_ENTRY_NOT_FOUND


@router.post("/ai-gateway/kv-cache/clear", status_code=status.HTTP_204_NO_CONTENT)
async def clear_kv_cache() -> None:
    store = get_chat_cache_store()
    if store is None:
        raise _KV_CACHE_UNAVAILABLE
    await store.clear_all()


def _semantic_entry_summary(row: SemanticCacheEntry) -> SemanticCacheEntrySummary:
    preview = json.dumps(row.payload)[:SEMANTIC_CACHE_PAYLOAD_PREVIEW_MAX_CHARS]
    return SemanticCacheEntrySummary(
        id=row.id,
        namespace=row.namespace,
        question=row.question,
        source_ref=row.source_ref,
        created_at=row.created_at,
        payload_preview=preview,
    )


@router.get("/ai-gateway/semantic-cache", response_model=SemanticCacheEntryPage)
async def list_semantic_cache_entries(
    namespace: str | None = Query(None),
    limit: int = Query(DEFAULT_SEMANTIC_CACHE_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: EmbeddingCacheStore = Depends(get_embedding_cache_store_dep),
) -> SemanticCacheEntryPage:
    rows, has_more, total = await store.list_entries(
        namespace=namespace, limit=limit, offset=offset
    )
    items = [_semantic_entry_summary(row) for row in rows]
    return SemanticCacheEntryPage(items=items, has_more=has_more, total=total)


@router.get("/ai-gateway/semantic-cache/{entry_id}", response_model=SemanticCacheEntryDetail)
async def get_semantic_cache_entry(
    entry_id: str,
    store: EmbeddingCacheStore = Depends(get_embedding_cache_store_dep),
) -> SemanticCacheEntryDetail:
    row = await store.get_entry(entry_id)
    if row is None:
        raise _SEMANTIC_ENTRY_NOT_FOUND
    return SemanticCacheEntryDetail(
        **_semantic_entry_summary(row).model_dump(),
        payload=row.payload,
    )


@router.delete("/ai-gateway/semantic-cache/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_semantic_cache_entry(
    entry_id: str,
    store: EmbeddingCacheStore = Depends(get_embedding_cache_store_dep),
) -> None:
    deleted = await store.delete_entry(entry_id)
    if not deleted:
        raise _SEMANTIC_ENTRY_NOT_FOUND


@router.post("/ai-gateway/semantic-cache/clear", status_code=status.HTTP_204_NO_CONTENT)
async def clear_semantic_cache(
    namespace: str | None = Query(None),
    store: EmbeddingCacheStore = Depends(get_embedding_cache_store_dep),
) -> None:
    await store.clear_all(namespace=namespace)


# --- Experiments (A/B + canary), ADR 0014 -------------------------------------


def _experiment_summary(row: Experiment) -> ExperimentSummary:
    return ExperimentSummary.model_validate(row, from_attributes=True)


def _experiment_detail(row: Experiment) -> ExperimentDetail:
    return ExperimentDetail(
        **_experiment_summary(row).model_dump(),
        variants=row.variants,
        guardrails=row.guardrails,
    )


@router.post("/experiments", response_model=ExperimentDetail, status_code=status.HTTP_201_CREATED)
async def create_experiment(
    body: CreateExperimentRequest,
    current_admin: User = Depends(get_current_admin),
    store: ExperimentStore = Depends(get_experiment_store_dep),
) -> ExperimentDetail:
    if await store.get_by_name(body.name) is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail=f"Experiment {body.name!r} already exists"
        )
    keys = [v.key for v in body.variants]
    if len(set(keys)) != len(keys):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="variant keys must be unique")
    row = await store.create(
        Experiment(
            name=body.name,
            kind=body.kind,
            unit_scope=body.unit_scope,
            description=body.description,
            variants=[v.model_dump() for v in body.variants],
            guardrails=body.guardrails.model_dump(),
            created_by=current_admin.id,
        )
    )
    return _experiment_detail(row)


@router.get("/experiments", response_model=ExperimentPage)
async def list_experiments(
    status_filter: ExperimentStatus | None = Query(None, alias="status"),
    limit: int = Query(DEFAULT_EXPERIMENT_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    store: ExperimentStore = Depends(get_experiment_store_dep),
) -> ExperimentPage:
    rows, has_more, total = await store.list_experiments(
        status=status_filter, limit=limit, offset=offset
    )
    return ExperimentPage(
        items=[_experiment_summary(r) for r in rows], has_more=has_more, total=total
    )


@router.get("/experiments/{experiment_id}", response_model=ExperimentDetail)
async def get_experiment(
    experiment_id: str,
    store: ExperimentStore = Depends(get_experiment_store_dep),
) -> ExperimentDetail:
    row = await store.get(experiment_id)
    if row is None:
        raise _EXPERIMENT_NOT_FOUND
    return _experiment_detail(row)


@router.patch("/experiments/{experiment_id}/status", response_model=ExperimentDetail)
async def update_experiment_status(
    experiment_id: str,
    body: UpdateExperimentStatusRequest,
    store: ExperimentStore = Depends(get_experiment_store_dep),
) -> ExperimentDetail:
    # A manual move to a terminal state stamps `decided_at`, same as the
    # canary auto-verdict does.
    decided = body.status in {
        ExperimentStatus.COMPLETED,
        ExperimentStatus.PROMOTED,
        ExperimentStatus.ROLLED_BACK,
    }
    row = await store.set_status(experiment_id, body.status, decided=decided)
    if row is None:
        raise _EXPERIMENT_NOT_FOUND
    return _experiment_detail(row)


@router.get("/experiments/{experiment_id}/results", response_model=ExperimentResults)
async def get_experiment_results(
    experiment_id: str,
    store: ExperimentStore = Depends(get_experiment_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
) -> ExperimentResults:
    row = await store.get(experiment_id)
    if row is None:
        raise _EXPERIMENT_NOT_FOUND
    return await experiment_results(store, trace_store, row)


# --- Training data / feedback harvest, ADR 0015 -------------------------------


@router.get("/training-data", response_model=TrainingExamplePage)
async def list_training_data(
    status_filter: TrainingExampleStatus | None = Query(None, alias="status"),
    source: str | None = Query(None),
    limit: int = Query(DEFAULT_TRAINING_DATA_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    store: TrainingExampleStore = Depends(get_training_example_store_dep),
) -> TrainingExamplePage:
    rows, has_more, total = await store.list_examples(
        status=status_filter, source=source, limit=limit, offset=offset
    )
    counts = await store.counts_by_status()
    return TrainingExamplePage(
        items=[TrainingExampleSummary.model_validate(r, from_attributes=True) for r in rows],
        has_more=has_more,
        total=total,
        counts_by_status=counts,
    )


@router.get("/training-data/{example_id}", response_model=TrainingExampleDetail)
async def get_training_example(
    example_id: str,
    store: TrainingExampleStore = Depends(get_training_example_store_dep),
) -> TrainingExampleDetail:
    row = await store.get(example_id)
    if row is None:
        raise _TRAINING_EXAMPLE_NOT_FOUND
    return TrainingExampleDetail.model_validate(row, from_attributes=True)


@router.patch("/training-data/{example_id}", response_model=TrainingExampleDetail)
async def update_training_example(
    example_id: str,
    body: UpdateTrainingExampleRequest,
    current_admin: User = Depends(get_current_admin),
    store: TrainingExampleStore = Depends(get_training_example_store_dep),
) -> TrainingExampleDetail:
    row = await store.set_status(example_id, body.status, reviewed_by=current_admin.id)
    if row is None:
        raise _TRAINING_EXAMPLE_NOT_FOUND
    return TrainingExampleDetail.model_validate(row, from_attributes=True)


@router.post("/training-data/harvest", response_model=HarvestResponse)
async def trigger_harvest() -> HarvestResponse:
    # Runs inline (not via Hatchet) so the admin sees the counts immediately;
    # it's idempotent, so a concurrent scheduled run can't corrupt anything.
    counts = await harvest_all()
    return HarvestResponse(feedback=counts["feedback"], eval=counts["eval"])


# --- Fine-tuning, ADR 0015 ----------------------------------------------------


def _finetune_summary(row) -> FineTuneJobSummary:
    return FineTuneJobSummary.model_validate(row, from_attributes=True)


@router.post("/finetune", response_model=FineTuneJobDetail, status_code=status.HTTP_202_ACCEPTED)
async def create_finetune(
    body: CreateFineTuneJobRequest,
    current_admin: User = Depends(get_current_admin),
    job_store: FineTuneJobStore = Depends(get_finetune_job_store_dep),
    training_store: TrainingExampleStore = Depends(get_training_example_store_dep),
) -> FineTuneJobDetail:
    job = await create_finetune_job(
        job_store,
        training_store,
        base_model=body.base_model,
        suffix=body.suffix,
        created_by=current_admin.id,
        hyperparams=body.hyperparams,
    )
    # The (simulated) training runs in the embedded Hatchet worker — same
    # durable-queue pattern as an eval run; see `finetune.tasks`.
    await run_finetune_job_task.aio_run_no_wait(FineTuneJobInput(job_id=job.id))
    return FineTuneJobDetail.model_validate(job, from_attributes=True)


@router.get("/finetune", response_model=FineTuneJobPage)
async def list_finetune(
    limit: int = Query(DEFAULT_FINETUNE_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    store: FineTuneJobStore = Depends(get_finetune_job_store_dep),
) -> FineTuneJobPage:
    rows, has_more, total = await store.list_jobs(limit=limit, offset=offset)
    return FineTuneJobPage(
        items=[_finetune_summary(r) for r in rows], has_more=has_more, total=total
    )


@router.get("/finetune/{job_id}", response_model=FineTuneJobDetail)
async def get_finetune(
    job_id: str,
    store: FineTuneJobStore = Depends(get_finetune_job_store_dep),
) -> FineTuneJobDetail:
    row = await store.get(job_id)
    if row is None:
        raise _FINETUNE_JOB_NOT_FOUND
    return FineTuneJobDetail.model_validate(row, from_attributes=True)


# --- Drift detection, ADR 0016 ------------------------------------------------


@router.get("/drift", response_model=DriftReportPage)
async def list_drift(
    limit: int = Query(DEFAULT_DRIFT_LIST_LIMIT, ge=1, le=180),
    store: DriftReportStore = Depends(get_drift_report_store_dep),
) -> DriftReportPage:
    rows = await store.list_recent(limit=limit)
    return DriftReportPage(
        items=[DriftReportSummary.model_validate(r, from_attributes=True) for r in rows]
    )


@router.get("/drift/{day}", response_model=DriftReportDetail)
async def get_drift(
    day: str,
    store: DriftReportStore = Depends(get_drift_report_store_dep),
) -> DriftReportDetail:
    row = await store.get(day)
    if row is None:
        raise _DRIFT_REPORT_NOT_FOUND
    return DriftReportDetail.model_validate(row, from_attributes=True)


# ---------------------------------------------------------------------------
# Retrieval evals (ADR 0018): labelled query→relevant-chunk datasets + runs that
# score the real retrieval pipeline against them. Mirrors the answer-quality
# dataset/run surface above, but a run carries a retrieval *config snapshot*
# (`RetrievalRunConfig`) instead of a model choice — that's the A/B knob.
# ---------------------------------------------------------------------------


async def _retrieval_suite_summary(
    suite: RetrievalEvalSuite, store: RetrievalEvalCatalogStore
) -> RetrievalEvalSuiteSummary:
    cases = await store.cases_for_suite(suite.id)
    return RetrievalEvalSuiteSummary(
        id=suite.id,
        name=suite.name,
        description=suite.description,
        case_count=len(cases),
        synced_at=suite.synced_at,
    )


@router.get("/retrieval-datasets", response_model=list[RetrievalEvalSuiteSummary])
async def list_retrieval_datasets(
    store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
) -> list[RetrievalEvalSuiteSummary]:
    return [await _retrieval_suite_summary(s, store) for s in await store.list_suites()]


@router.get("/retrieval-datasets/{suite_id}/cases", response_model=list[RetrievalEvalCaseSummary])
async def list_retrieval_dataset_cases(
    suite_id: str,
    store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
) -> list[RetrievalEvalCaseSummary]:
    if await store.get_suite(suite_id) is None:
        raise _RETRIEVAL_SUITE_NOT_FOUND
    return [
        RetrievalEvalCaseSummary.model_validate(row, from_attributes=True)
        for row in await store.cases_for_suite(suite_id)
    ]


@router.post(
    "/retrieval-datasets/import",
    response_model=RetrievalDatasetImportResponse,
    status_code=status.HTTP_201_CREATED,
)
async def import_retrieval_dataset(
    name: str = Form(...),
    description: str | None = Form(None),
    dataset_format: DatasetFormat | None = Form(None, alias="format"),
    file: UploadFile = File(...),
    store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
) -> RetrievalDatasetImportResponse:
    """Create a labelled retrieval dataset from an uploaded YAML/CSV/JSON file of
    `{id, query, relevant_chunk_ids}` cases. Unlike the answer-quality datasets
    there's no reserved code-sourced name to protect — every retrieval dataset is
    admin-imported."""
    existing = next((s for s in await store.list_suites() if s.name == name), None)
    if existing is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail=f"A retrieval dataset named {name!r} already exists"
        )
    fmt = dataset_format or _format_from_filename(file.filename)
    content = await file.read()
    try:
        cases = parse_retrieval_dataset(content, fmt)
    except DatasetParseError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.errors) from exc
    suite = RetrievalEvalSuite(
        id=uuid7(),
        name=name,
        description=description,
        content_hash=f"import:{uuid7()}",
        synced_at=naive_utcnow(),
    )
    case_rows = [
        RetrievalEvalCaseRow(
            suite_id=suite.id,
            case_id=case.id,
            query=case.query,
            relevant_chunk_ids=list(case.relevant_chunk_ids),
        )
        for case in cases
    ]
    await store.create_suite(suite, case_rows)
    return RetrievalDatasetImportResponse(
        suite=RetrievalEvalSuiteSummary(
            id=suite.id,
            name=suite.name,
            description=suite.description,
            case_count=len(case_rows),
            synced_at=suite.synced_at,
        ),
        imported_count=len(case_rows),
    )


@router.get("/retrieval-datasets/{suite_id}/export")
async def export_retrieval_dataset_route(
    suite_id: str,
    dataset_format: DatasetFormat = Query(DatasetFormat.YAML, alias="format"),
    store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
) -> Response:
    suite = await store.get_suite(suite_id)
    if suite is None:
        raise _RETRIEVAL_SUITE_NOT_FOUND
    cases = [
        RetrievalEvalCase(
            id=row.case_id, query=row.query, relevant_chunk_ids=list(row.relevant_chunk_ids)
        )
        for row in await store.cases_for_suite(suite_id)
    ]
    content = export_retrieval_dataset(cases, dataset_format)
    media_types = {
        DatasetFormat.YAML: "application/yaml",
        DatasetFormat.CSV: "text/csv",
        DatasetFormat.JSON: "application/json",
    }
    filename = f"{suite.name}.{dataset_format.value}"
    return Response(
        content=content,
        media_type=media_types[dataset_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/retrieval-datasets/{suite_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_retrieval_dataset(
    suite_id: str,
    store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
) -> None:
    if await store.get_suite(suite_id) is None:
        raise _RETRIEVAL_SUITE_NOT_FOUND
    await store.delete_suite(suite_id)


def _to_retrieval_run_summary(
    run: RetrievalEvalRun, suite_name: str | None
) -> RetrievalEvalRunSummary:
    return RetrievalEvalRunSummary(
        id=run.id,
        suite_id=run.suite_id,
        suite_name=suite_name,
        triggered_by=run.triggered_by,
        case_ids=run.case_ids,
        status=run.status,
        config=run.config,
        k_values=run.k_values,
        aggregate=run.aggregate,
        scored_count=run.scored_count,
        skipped_count=run.skipped_count,
        total_count=run.total_count,
        started_at=run.started_at,
        ended_at=run.ended_at,
    )


@router.post(
    "/retrieval-evals/runs",
    response_model=RetrievalEvalRunSummary,
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_retrieval_eval_run(
    body: TriggerRetrievalEvalRunRequest,
    current_admin: User = Depends(get_current_admin),
    catalog_store: RetrievalEvalCatalogStore = Depends(get_retrieval_eval_catalog_store_dep),
    run_store: RetrievalEvalRunStore = Depends(get_retrieval_eval_run_store_dep),
) -> RetrievalEvalRunSummary:
    suite = await catalog_store.get_suite(body.suite_id)
    if suite is None:
        raise _RETRIEVAL_SUITE_NOT_FOUND
    rows = await catalog_store.cases_for_suite(body.suite_id)
    case_ids = {row.case_id for row in rows}
    if body.case_ids:
        unknown = [c for c in body.case_ids if c not in case_ids]
        if unknown:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, detail=f"Unknown case ids: {', '.join(unknown)}"
            )
    if not rows:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Dataset has no cases to run")

    run = await run_store.create_run(
        RetrievalEvalRun(
            id=uuid7(),
            suite_id=body.suite_id,
            triggered_by=current_admin.id,
            case_ids=list(body.case_ids) if body.case_ids else None,
            status="RUNNING",
            config=body.config.model_dump(exclude_none=True),
            k_values=list(body.k_values) if body.k_values else list(DEFAULT_K_VALUES),
            started_at=naive_utcnow(),
        )
    )
    # One Hatchet task for the whole run (not one per case, unlike the
    # answer-quality path) — see `evals.retrieval_tasks`' docstring for why.
    await run_retrieval_eval_run_task.aio_run_no_wait(RetrievalEvalRunInput(run_id=run.id))
    return _to_retrieval_run_summary(run, suite.name)


@router.get("/retrieval-evals/runs", response_model=RetrievalEvalRunPage)
async def list_retrieval_eval_runs(
    suite_id: str | None = Query(None),
    limit: int = Query(DEFAULT_EVAL_RUN_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: RetrievalEvalRunStore = Depends(get_retrieval_eval_run_store_dep),
) -> RetrievalEvalRunPage:
    rows, has_more, total = await store.list_runs_with_suite_name(
        suite_id=suite_id, limit=limit, offset=offset
    )
    return RetrievalEvalRunPage(
        items=[_to_retrieval_run_summary(run, suite_name) for run, suite_name in rows],
        has_more=has_more,
        total=total,
    )


@router.get("/retrieval-evals/runs/{run_id}", response_model=RetrievalEvalRunDetail)
async def get_retrieval_eval_run(
    run_id: str,
    store: RetrievalEvalRunStore = Depends(get_retrieval_eval_run_store_dep),
) -> RetrievalEvalRunDetail:
    row = await store.get_run_with_suite_name(run_id)
    if row is None:
        raise _RETRIEVAL_RUN_NOT_FOUND
    run, suite_name = row
    results = await store.results_for_run(run_id)
    return RetrievalEvalRunDetail(
        **_to_retrieval_run_summary(run, suite_name).model_dump(),
        results=[
            RetrievalEvalCaseResultSummary.model_validate(r, from_attributes=True) for r in results
        ],
    )


@router.post("/retrieval-evals/runs/{run_id}/reconcile", response_model=RetrievalEvalRunSummary)
async def reconcile_retrieval_eval_run_endpoint(
    run_id: str,
    store: RetrievalEvalRunStore = Depends(get_retrieval_eval_run_store_dep),
) -> RetrievalEvalRunSummary:
    """Manual retry for a run stuck in RUNNING (its worker/broker never came
    back), regardless of age. No-op (but still 200) if the run isn't RUNNING."""
    if await store.get_run(run_id) is None:
        raise _RETRIEVAL_RUN_NOT_FOUND
    await reconcile_retrieval_eval_run(run_id)
    refreshed = await store.get_run_with_suite_name(run_id)
    assert refreshed is not None
    return _to_retrieval_run_summary(*refreshed)
