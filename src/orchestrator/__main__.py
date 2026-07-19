"""`python -m orchestrator` — the worker process entry point (ADR 0020).

This module is the worker's **composition root**: it imports every task
module (so each `@hatchet.task` registers on the shared client) and hands the
resulting list to `run_worker`. Like `api.app`, it's allowed to import the
business-domain packages — the standalone/extractable rule applies to the
rest of `orchestrator` (`client`, `worker`), not to this executable entry,
which nothing imports as a library.

Run as its own process (never inside uvicorn): `just up` backgrounds it, and
`local/docker-compose.yml`'s `worker` service runs it in the containerized
profile. Needs `HATCHET_CLIENT_TOKEN` — without it `run_worker` refuses to
start rather than retry-loop against an engine it can't authenticate to.

Prewarms the embedding model before serving, the same reason `api.app`'s
lifespan does: a chat turn's retrieval and every ingestion call embed, and
paying the multi-second model load once at startup keeps the first task fast.
"""

import logging
from collections.abc import AsyncIterator

from ai_gateway.embeddings import prewarm_embeddings
from ai_gateway.reranking import prewarm_reranker

# Importing each task module registers its @hatchet.task on the shared client.
from evals.retrieval_tasks import run_retrieval_eval_run_task
from evals.tasks import run_eval_case_task
from experiments.tasks import run_canary_check
from feedback.tasks import run_harvest
from finetune.tasks import run_finetune_job_task
from ingestion.tasks import ingest_file_task
from observability.tasks import run_daily_stats, run_drift_detection
from api.chat_task import chat_turn
from api.runtime import install_postgres_checkpointer
from finetune import resync_finetuned_models
from observability.otel import configure as configure_tracing
from observability.otel import tracing_enabled
from orchestrator.worker import run_worker
from settings import get_settings

logger = logging.getLogger(__name__)

# Every task this worker executes. A task missing here is registered with the
# engine by its decorator but never picked up, so it would queue forever.
WORKER_TASKS = [
    chat_turn,
    ingest_file_task,
    run_eval_case_task,
    run_retrieval_eval_run_task,
    run_finetune_job_task,
    run_harvest,
    run_canary_check,
    run_daily_stats,
    run_drift_detection,
]


async def _lifespan() -> AsyncIterator[None]:
    """A bare async generator (the SDK iterates it, not an
    `@asynccontextmanager`), run on the worker's own event loop before it
    serves tasks — the only safe place to touch the DB, so the process-cached
    asyncpg engine binds to the loop tasks actually run on (see
    `orchestrator.worker.Lifespan`)."""
    # Attach the OTel provider + `HatchetInstrumentor` *before* the first task
    # runs. The instrumentor propagates each Hatchet run's trace context into
    # the `@observe`/`gateway_call`/`model_attempt` spans (which already carry
    # the system prompt, input, output, tokens and cost) and — with
    # `hatchet_otel_collector_enabled` — ships them to the engine's own OTLP
    # collector, so the dashboard's per-run Traces tab shows the full waterfall
    # instead of the "engine-generated spans only" banner. Configured lazily
    # (on the first `@observe`), the instrumentor would attach mid-task, too
    # late to correlate that run's custom spans. Guarded so tracing stays
    # keyless-is-free (`observability.otel`'s contract).
    if tracing_enabled():
        configure_tracing()
    if not await prewarm_embeddings():
        raise RuntimeError(
            "embedding model failed to load — the worker's chat/ingestion "
            "tasks would silently degrade to no-embedding; refusing to start"
        )
    # Best-effort (unlike embeddings): the reranker degrades to RRF order, so a
    # load failure mustn't block startup. But this process *runs* the chat turn,
    # so warming it here is what keeps the first `search_documents` from paying
    # the cross-encoder load inside its `retrieval.rerank` span.
    if await prewarm_reranker(get_settings().reranker_model):
        logger.info("reranker model pre-warmed")
    # This process *runs* the chat turn, so it must checkpoint into the same
    # Postgres the API serves history from — otherwise a turn's messages land
    # in the import-time `InMemorySaver` and the sidebar/history stay empty
    # (ADR 0020: the worker is its own process, not embedded in uvicorn, so it
    # doesn't inherit `api.app`'s lifespan swap). Bound to this loop, closed
    # on shutdown.
    checkpoint_pool = await install_postgres_checkpointer()
    # Re-register any fine-tuned models with the gateway registry in this
    # process (process-local; the durable record is `finetune_jobs`), so a
    # task running on a tuned model prices it correctly. Best-effort.
    try:
        await resync_finetuned_models()
    except Exception:  # noqa: BLE001 — best-effort, must not block startup
        logger.exception("fine-tuned model registry re-sync failed at startup")
    try:
        yield
    finally:
        await checkpoint_pool.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    run_worker(WORKER_TASKS, lifespan=_lifespan)


if __name__ == "__main__":
    main()
