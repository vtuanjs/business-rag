"""Custom FastAPI surface in front of the RAG chat graph.

Run directly with uvicorn (`just dev`, or the production Dockerfile's uvicorn
invocation) — the web UI is a separate service (`just web-dev` or the "app"
profile's nginx container), never served from this app. The chat endpoints
use `chat_graph`, a separate compilation of the graph builder with a
Postgres-backed checkpointer (wired up in `lifespan` below), so a `thread_id`
threads conversation history across calls — and across process restarts —
and the sidebar can list/restore threads.

This module owns app wiring only (logging setup, lifespan, middleware,
routes) — routes are thin Depends-wiring that delegate to
`api.service` for the actual request handling.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from ai_gateway.embeddings import prewarm_embeddings
from ai_gateway.reranking import prewarm_reranker
from ai_gateway.settings import get_settings as get_gateway_settings
from evals.retrieval_tasks import reconcile_stale_retrieval_eval_runs
from evals.tasks import reconcile_stale_eval_runs
from feedback.tasks import harvest_all
from finetune import resync_finetuned_models
from observability.otel import configure as configure_tracing
from observability.otel import tracing_enabled
from observability.scheduler import run_daily_stats_if_due, run_drift_if_due
from settings import get_settings
from api import service
from api.admin import router as admin_router
from api.chat_task import stream_chat_via_orchestrator
from api.runtime import get_chat_graph, install_postgres_checkpointer
from api.documents import router as documents_router
from api.platform import router as platform_router
from api.schemas import (
    ChatMessageFeedbackRequest,
    ChatMessageFeedbackResponse,
    ChatRequest,
    ChatThreadDetail,
    ChatThreadPage,
    RenameThreadRequest,
)
from auth import get_current_user
from auth.router import router as auth_router
from middlewares import JWTAuthMiddleware, RequestContextFilter, RequestIDMiddleware
from pkg.logging_utils import configure_app_logging
from storages import (
    ChatFeedbackStore,
    ChatThreadStore,
    User,
    get_chat_feedback_store,
    get_chat_thread_store,
)
from storages.rustfs import ensure_bucket

# uvicorn configures the root logger (via its own log_config) before
# importing this module, so plain logging.basicConfig() here would be a
# silent no-op — it only applies handlers when the root logger has none yet.
# Attach our handler/level directly instead so file logging actually works.
_settings = get_gateway_settings()
configure_app_logging(
    log_dir=Path(__file__).resolve().parents[2] / "logs",
    level=_settings.log_level,
    max_bytes=_settings.log_max_bytes,
    backup_count=_settings.log_backup_count,
    filters=[RequestContextFilter()],
)

logger = logging.getLogger(__name__)


# The Hatchet worker that executes background jobs and chat turns runs as its
# own process (`python -m orchestrator`, ADR 0020) — the V1 SDK doesn't
# support embedding it in the web server. This process only *dispatches* to
# the engine (chat via `api.chat_task`, admin evals/finetune via `api.admin`).


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Stand up the OTel provider (and, with a real Hatchet token, the
    # `HatchetInstrumentor`) at startup rather than lazily on the first
    # `@observe`, so background document-ingestion spans and any API-side
    # sessions export from the first request. The worker process does the same
    # in its own lifespan — that is the one that matters for chat-turn traces,
    # since chat runs there. Guarded: keyless-is-free.
    if tracing_enabled():
        configure_tracing()
    await ensure_bucket()
    # Load the embedding model now, not on the first request that routes a
    # tool or does a document search — construction loads weights (seconds)
    # and blocks the event loop, so paying it once at startup keeps the first
    # real request fast. Required, not best-effort: a False result (extra not
    # installed, or the model failed to load) means every tool-routing,
    # document search, and ingestion call would silently degrade to "no
    # embedding" for the life of the process — fail startup loudly instead of
    # masking it.
    if not await prewarm_embeddings():
        raise RuntimeError(
            "embedding model failed to load — check dependencies "
            "(langchain-huggingface/sentence-transformers) or fix the "
            "embedding_model_chain config; refusing to start with tool "
            "routing/document search silently broken"
        )
    logger.info("embedding model pre-warmed")
    # Best-effort (the reranker degrades to RRF order, so a failure here mustn't
    # block startup): warm the cross-encoder so the first `search_documents`
    # doesn't pay its (568M-param, seconds-long) load inside the
    # `retrieval.rerank` span.
    if await prewarm_reranker(get_settings().reranker_model):
        logger.info("reranker model pre-warmed")
    pool = await install_postgres_checkpointer()
    # Best-effort: covers an eval run orphaned by a crash the broker itself
    # didn't survive (task_acks_late's redelivery only helps when the broker
    # does). A failure here (e.g. Redis unreachable) shouldn't block startup —
    # eval runs are an admin-only surface, not the chat request path.
    try:
        await reconcile_stale_eval_runs()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("eval run reconciliation failed at startup")
    # Same reasoning for retrieval-eval runs, which are orphaned as a whole run
    # rather than per-case (one task per run — see `evals.retrieval_tasks`).
    try:
        await reconcile_stale_retrieval_eval_runs()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("retrieval eval run reconciliation failed at startup")
    # Catch-up check for the daily-stats rollup (`observability.daily_stats`)
    # — the Hatchet cron (`observability.tasks`) owns the recurring 00:00
    # schedule, so this only covers the engine (or this deployment) having
    # been down over a scheduled fire. Both call the same claim-then-complete
    # entry point, so the two triggers can't double-run the same day, and
    # `run_daily_stats_if_due` itself backfills every missed day in its
    # window, not just the most recent one. Best-effort, same reasoning as
    # eval reconciliation above.
    #
    # (There is no trace-archive catch-up any more: the archiver is gone with
    # `trace_spans`, and retention is pg_partman's own partition drop —
    # ADR 0021 supersedes ADR 0010.)
    try:
        await run_daily_stats_if_due()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("daily stats catch-up check failed at startup")
    # Same catch-up reasoning again, for drift detection (ADR 0016) — a
    # missed daily fire computes yesterday's DriftReport on next startup.
    try:
        await run_drift_if_due()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("drift detection catch-up check failed at startup")
    # Daily training-data harvest catch-up (ADR 0015) — idempotent, so
    # running here plus the cron plus an admin trigger just re-confirms rows.
    try:
        await harvest_all()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("training-data harvest catch-up failed at startup")
    # Re-register every succeeded fine-tuned model with the gateway so its
    # price/capabilities are known in this process (the registry is
    # process-local; the durable record is `finetune_jobs`). Best-effort.
    try:
        await resync_finetuned_models()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("fine-tuned model registry re-sync failed at startup")
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="Business RAG", version="0.1.0", lifespan=lifespan)
# Added in reverse-of-execution order — Starlette runs the *last*-added
# middleware first: RequestIDMiddleware outermost so request_id is set (for
# logging) before anything else runs; CORSMiddleware next so it can answer a
# cross-origin preflight OPTIONS request itself, before JWTAuthMiddleware
# would otherwise reject it for lacking a bearer token.
app.add_middleware(JWTAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIDMiddleware)
app.include_router(auth_router)
app.include_router(platform_router)
app.include_router(admin_router)
app.include_router(documents_router)


@app.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> EventSourceResponse:
    """Thread resolution (and its ownership check) stays on the request so a
    caller still gets a 403/404 synchronously; the turn itself is dispatched
    to the orchestrator and streamed back (ADR 0020). Building the state and
    context moved into the task — it hydrates the image from `ObjectStore`
    there, so the bytes never enter the queue (`api.chat_task`)."""
    thread_id = await service.resolve_chat_thread_id(body, current_user, chat_thread_store)
    return EventSourceResponse(stream_chat_via_orchestrator(thread_id, body, str(current_user.id)))


@app.get("/chat/threads", response_model=ChatThreadPage)
async def list_chat_threads(
    limit: int = Query(service.DEFAULT_THREAD_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> ChatThreadPage:
    return await service.list_chat_threads(
        get_chat_graph(), current_user, chat_thread_store, limit=limit, offset=offset
    )


@app.get("/chat/threads/{thread_id}", response_model=ChatThreadDetail)
async def get_chat_thread(
    thread_id: str,
    limit: int = Query(service.DEFAULT_MESSAGE_PAGE_LIMIT, ge=1, le=200),
    before: int | None = Query(None, ge=0),
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> ChatThreadDetail:
    return await service.get_chat_thread(
        get_chat_graph(), thread_id, current_user, chat_thread_store, limit=limit, before=before
    )


@app.post("/chat/threads/{thread_id}/pin", status_code=204)
async def pin_chat_thread(
    thread_id: str,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> None:
    await service.set_chat_thread_pinned(thread_id, current_user, chat_thread_store, pinned=True)


@app.delete("/chat/threads/{thread_id}/pin", status_code=204)
async def unpin_chat_thread(
    thread_id: str,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> None:
    await service.set_chat_thread_pinned(thread_id, current_user, chat_thread_store, pinned=False)


@app.patch("/chat/threads/{thread_id}", status_code=204)
async def rename_chat_thread(
    thread_id: str,
    body: RenameThreadRequest,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> None:
    await service.rename_chat_thread(thread_id, current_user, chat_thread_store, title=body.title)


@app.post(
    "/chat/threads/{thread_id}/messages/{message_index}/feedback",
    response_model=ChatMessageFeedbackResponse,
)
async def submit_chat_message_feedback(
    thread_id: str,
    message_index: int,
    body: ChatMessageFeedbackRequest,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
    chat_feedback_store: ChatFeedbackStore = Depends(get_chat_feedback_store),
) -> ChatMessageFeedbackResponse:
    return await service.submit_chat_message_feedback(
        thread_id,
        message_index,
        current_user,
        chat_thread_store,
        chat_feedback_store,
        rating=body.rating,
        comment=body.comment,
    )


@app.delete("/chat/threads/{thread_id}", status_code=204)
async def delete_chat_thread(
    thread_id: str,
    current_user: User = Depends(get_current_user),
    chat_thread_store: ChatThreadStore = Depends(get_chat_thread_store),
) -> None:
    await service.delete_chat_thread(get_chat_graph(), thread_id, current_user, chat_thread_store)
