# 0020 — Hatchet replaces Celery; chat runs as a task with per-user back-pressure

## Context

Background work ran on Celery: a Redis broker, a Beat timer, and a separate
worker container (`local/docker-compose.yml`'s `worker` service running
`celery -A celery_app worker -B`). Every task was a sync `def` wrapping async
logic through `pkg.utils.run_async`, because Celery tasks can't be `async`.

Celery gave us a queue and a schedule, but no durability we weren't already
hand-rolling around its gaps:

- **Crash recovery** leaned on `task_acks_late`/`task_reject_on_worker_lost`
  (broker redelivery when a *worker* dies) plus `reconcile_stale_*_runs`
  startup sweeps (for when the *broker* didn't survive — Redis without
  persistence restarting empty).
- **Idempotent scheduling** across Beat + a backend startup catch-up + several
  replicas was `JobCheckpointStore`'s two-phase `(name, run_date)` claim.
- **`run_async`** existed solely so a sync task body could drive async code
  against the process-cached asyncpg engine without binding it to a
  torn-down loop.

Separately, chat had **no back-pressure of any kind**. There was no per-user
rate limit or concurrency control anywhere in `src/` — a user could open ten
tabs and run ten concurrent turns, each burning a full provider fallback
chain.

## Decision

Replace Celery with **Hatchet** (`hatchet-sdk`), a durable-execution engine
whose tasks are natively `async`, and route **chat through it too**.

- **`src/orchestrator/`** is the single package that imports `hatchet_sdk`,
  the same rule `ai_gateway` holds for provider SDKs. Task modules import
  `hatchet`/`Context`/`EmptyModel`/concurrency+rate-limit types from its
  public seam, so an SDK upgrade or an orchestrator swap is a change to one
  package rather than to six. `client.py` builds the one shared client;
  `worker.py` runs the embedded worker; `__init__.py` re-exports the seam.
- **The worker is embedded in the app process** (`api.app`'s lifespan), on
  FastAPI's own event loop — there is no worker container. The public
  `Worker.start()` insists on owning a fresh event loop (`_setup_loop()`
  raises `LoopAlreadyRunningError`), and a worker on its own thread+loop
  would break the `@lru_cache`d, loop-bound asyncpg engine every task uses,
  so `orchestrator.worker` drives the SDK's `_aio_start()` coroutine on the
  existing loop instead. That one private-API dependency is pinned by
  `tests/test_orchestrator.py` so an SDK change fails in CI, not at runtime.
- **All seven background tasks** (`evals`, `retrieval-eval`, `finetune`,
  `harvest`, `canary`, `daily-stats`, `drift`) become `@hatchet.task`; the
  three former Beat schedules become `on_crons`. Each carries an explicit
  `execution_timeout` — the SDK's 60s default would cut off a legitimate eval
  case or harvest mid-flight.
- **Chat is a task** (`api.chat_task`, ADR-cross-ref [0021] for the tracing
  half): one turn at a time per user (`ConcurrencyExpression` keyed on
  `user_id`, `max_runs=1`, `GROUP_ROUND_ROBIN` so a second turn **queues**
  rather than being rejected or cancelling the first), plus a per-user
  `RateLimit` (`HATCHET_CHAT_RATE_LIMIT`, default 10/min). Admin-triggered
  eval fan-out shares the worker but is deliberately exempt from both — it's
  an admin running a whole suite on purpose, and the gateway's own circuit
  breaker absorbs the burst.
- **The SSE wire protocol is unchanged** (`thread`/`status`/`token`/`done`/
  `error`). The route dispatches the turn and relays Hatchet's stream
  (`ctx.aio_put_stream` → `runs.subscribe_to_stream`) back as SSE, so the web
  UI is untouched.
- **`JobCheckpointStore` and the `reconcile_stale_*` sweeps stay.** Hatchet's
  own worker-loss reassignment covers a dead worker, but the startup
  catch-up still guards against the engine being down over a cron fire, and
  the two-phase claim still matters because every backend replica now embeds
  a worker (so a cron fire and a startup check can still race). `run_async`
  is **deleted** — nothing wraps async in sync any more.
- **Deployment**: `hatchet-lite` (engine + API + dashboard in one container,
  Postgres as its queue) on a `hatchet` database co-located on the app's
  existing `postgres` server — a separate database Hatchet migrates itself,
  not a second Postgres container. `SERVER_LIMITS_DEFAULT_TENANT_RETENTION_PERIOD=336h`
  gives the 14-day run/event rotation. Production is expected to run the full
  stack or the Helm chart; nothing in `src/` depends on which is behind
  `HATCHET_CLIENT_TOKEN`.

### Keyless-is-free

`orchestrator.client` falls back to a **fabricated but structurally valid**
JWT (its claims carry the compose engine's address, from `HatchetSettings`)
when `HATCHET_CLIENT_TOKEN` is unset — because constructing the client
decodes the token's claims, and a plain placeholder raises at import. This
keeps `import api.app`, and the whole offline test suite, working with no
token and no engine. It is not a working credential: the embedded worker
refuses to start without a real token, and a dispatch with no engine fails
loudly at call time, the way Celery did with no broker. Hatchet is a hard
requirement once anything is enqueued, unlike the optional `REDIS_URL` cache.

## Consequences

- One fewer moving part in the deployment (no worker container), and one
  fewer conceptual layer (no broker-vs-result-backend, no `run_async`).
- The chat request path now spans a queue hop. The main risk is Hatchet's
  documented rule that **stream events published before a consumer subscribes
  are dropped**: the relay dispatches immediately before subscribing to
  minimise that window, emits the `thread` event itself (so the id can't be
  lost), and the reply is checkpointed regardless — a dropped frame costs
  display text, not state. Verify against a live engine before relying on it.
- A queued turn genuinely waits (FIFO per user). The frontend can surface a
  "queued" state later; `statusText()` maps unknown statuses to nothing, so
  it degrades silently until then.
- The embedded worker shares the API's event loop and process, so its slot
  count (`orchestrator.worker._DEFAULT_SLOTS`) bounds cross-user parallelism
  against request handling. Fine at this scale; a separate worker deployment
  is the escape hatch if that ever bites.
