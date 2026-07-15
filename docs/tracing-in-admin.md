# Tracing & evaluation in the admin dashboard (replacing Langfuse)

Status: **proposal** — not yet built. This is the design record for moving
observability off Langfuse and into a self-hosted, OpenTelemetry-based surface
that our own `/admin` dashboard owns end-to-end. The decision itself is recorded
in [ADR 0008](adr/0008-observability-in-app-otel-not-langfuse.md); this doc holds
the design, data model, and migration plan.

## Why replace Langfuse

Langfuse works, but it is an *external* system, and that is exactly the wall we
keep hitting: everything interesting has to round-trip through its API and its
UI, which we don't control.

- **Deep integration is hard.** An eval authored in source (`GOLDEN_SET` in
  `evals/`) has no way to *become* something an admin can run from a
  dashboard. Today the loop is: edit Python → `just eval` on a CI runner →
  results land as scores on anonymous Langfuse traces. There is no "admin opens
  the dashboard, sees the eval suite we defined in code, clicks Run, watches it
  execute against live models, reads the results." That is the feature we
  actually want, and Langfuse's model (traces/scores it ingests, dashboards you
  click together in its UI) doesn't give it to us.
- **Monitoring-as-code is a workaround, not a fix.** We already felt this pain:
  `ai_tutor/observability/langfuse_monitoring.py` + `just langfuse-bootstrap`
  exists *only* to push score configs and dashboard widgets into Langfuse from
  versioned specs, because clicked-in-a-UI dashboard state lives on one server
  and can't be reviewed or diffed. Two manual steps still can't be automated
  (pinning a widget, wiring an alert). We are fighting the tool.
- **Our data lives in our Postgres already.** Escalations, accounts, chat
  history, the semantic cache — all in our DB, all queryable by `/admin`. Traces
  and eval results are the one class of operational data that *isn't*, which is
  why they can't be joined against anything or surfaced next to the escalation
  backlog the admin is already reviewing.

**Decision:** instrument with **OpenTelemetry** (vendor-neutral API — no lock-in
to the next backend either), export spans into **our own Postgres tables** via a
`storages` Protocol, and build the **sessions / tracing / evaluate** surface into
the existing `/admin` area. Evals defined in source sync to a DB catalog (same
pattern as `just sync-tools` / `just sync-examples`) so an admin can run them
from the dashboard.

## What we get (required features)

1. **Sessions** — group the spans of one logical interaction (a chat thread turn,
   a hint request, a solution request) under one session/trace id, browsable in
   `/admin`. Reuses the request-id / thread-id / user-id context we *already*
   propagate (`middlewares/`, `pkg.logging_utils`) — those become span
   attributes instead of just log-line fields.
2. **Tracing** — per-call model attempts with latency, tokens, cost, cache hits,
   fallback/circuit outcomes. This data already exists as `CallEvent`s
   (`ai_gateway/tracing.py`); we change where it's *exported*, not what's
   captured.
3. **Evaluate** — both scoring paths we already run, now first-class in the DB
   and the UI:
   - **Code evaluation** — deterministic checks (`CODE_CRITERIA` in
     `evals/runner.py`): exact/ground-truth checks, free.
   - **LLM-as-judge** — `JudgeModule` (`TaskType.JUDGE`), one criterion per call.
   - Suites defined in source (`GOLDEN_SET`) **sync to a DB catalog**; an admin
     runs a suite from the dashboard; results (per-case pass/fail, per-criterion
     mean, failure taxonomy) persist and render in `/admin`.

## Current state — what touches Langfuse (the removal surface)

The good news: the codebase is already built around a **tracer Protocol** and a
**thin langfuse-utils seam**, so this is a backend swap behind stable interfaces,
not a rewrite of instrumentation call sites.

| File | Langfuse coupling | Fate |
|---|---|---|
| `ai_gateway/tracing.py` | `LangfuseCostTracer` (a `GatewayTracer`), composed in `get_gateway()` | Replace with `OtelTracer` — same Protocol, emits OTel spans/metrics |
| `ai_tutor/langfuse_utils.py` | `langfuse_callbacks`, `score_current_trace`, `update_current_observation`, `update_current_span` | Replace with an OTel-backed module (same function names/shape) |
| `agents/flows/tutor_flow.py` | `@observe` spans, score emission | Swap decorator/import; call sites unchanged |
| `evals/runner.py` | `@observe`, `langfuse_callbacks`, `score_current_trace`, `update_current_span` | Swap imports; add DB persistence of results |
| `api/service.py` | `langfuse_callbacks()` on graph invoke, `propagate_attributes` | Swap to OTel context propagation |
| `tools/router.py` | `score_current_trace` (`router_degraded`) | Swap import |
| `ai_tutor/observability/langfuse_monitoring.py` + `__main__.py` | entire monitoring-as-code CLI | **Delete** — dashboards are now in-app, defined by our own admin UI |
| `pyproject.toml`, `.env*`, `Justfile`, CI | `langfuse` dep, `LANGFUSE_*` env, `just langfuse-bootstrap` | Remove dep + env; drop the bootstrap recipe |
| `docs/ai.md`, `README.md`, `CLAUDE.md` | Langfuse references throughout | Update |

Two properties of the existing design make this clean and must be preserved:

- **`ai_gateway` must not import the tutor-domain packages** (`agents`,
  `evals`, `examples`, `modules`, `tools`, etc. — `.claude/rules/architecture.md`).
  `LangfuseCostTracer` duplicated `score_current_trace` rather than importing it
  for exactly this reason. The OTel SDK, like `langfuse` today, is a *base*
  dependency (not tutor-specific), so importing the OTel API inside `ai_gateway`
  is in bounds — keep the emitter self-contained there.
- **Keyless = no-op.** Every Langfuse hook is gated on `LANGFUSE_PUBLIC_KEY` so
  the suite and local dev run with no network. The OTel replacement keeps the
  same contract: **tracing off unless configured**, best-effort, never breaks the
  traced call. The gate flips to "is the OTel exporter configured" (see below);
  tests still run fully offline.

## Proposed architecture

```
                       instrumentation (OTel API — vendor-neutral)
  ai_gateway/tracing.py  ── OtelTracer (GatewayTracer)  ─┐
  observability/otel.py  ── spans + scores               ├─► OTel SDK TracerProvider
  api/service.py  ── context propagation                 ┘        │
                                                                   │ custom SpanProcessor/Exporter
                                                                   ▼
                                    storages.TraceStore / storages.SessionStore  (Protocol)
                                                                   │
                                                    storages/postgres  (new tables)
                                                                   ▼
                            api/admin.py  ── /admin/traces, /admin/sessions, /admin/evals
                                                                   ▼
                                    web/src/app/admin  ── Sessions | Traces | Evaluate tabs
```

Instrumentation speaks the OTel API (so we could later point at Jaeger/Tempo/an
OTLP collector by config alone). The **default, in-app** exporter is a custom
span processor that writes into our Postgres via a `storages` Protocol — that is
what makes the admin dashboard able to deeply integrate.

### Why OTel rather than "just write rows ourselves"

We already have `CallEvent` and could write our own trace rows directly. OTel
buys three things worth the SDK dependency: (1) **context propagation** — the
session/parent-span plumbing across async boundaries is the hard part, and OTel
solves it; (2) an **escape hatch** — if the in-app dashboard ever isn't enough,
flip a config to also export OTLP to a real tracing backend without touching
instrumentation; (3) **ecosystem instrumentation** for FastAPI/httpx if we want
it later. The custom Postgres exporter is the only bespoke piece.

## Data model (new Postgres tables)

Schema lives in `src/storages/postgres/models.py` (SQLModel), migration
**autogenerated** via `just db-makemigration` — never hand-written
(`.claude/rules/architecture.md`). All columns SQLite-friendly (plain `JSON`,
string enums) so `tests/conftest.py`'s in-memory engine keeps working, same as
`ToolEscalation`.

- **`trace_sessions`** — one logical interaction. `id` (uuid7), `kind`
  (`chat`|`hint`|`solution`|`eval`), `user_id?`, `thread_id?`, `request_id?`,
  `started_at`, `ended_at?`, roll-up aggregates (`total_cost_usd`,
  `total_tokens`, `span_count`), `status`.
- **`trace_spans`** — one span. `id`, `session_id` (FK, indexed), `parent_id?`,
  `name`, `kind` (`gateway_call`|`model_attempt`|`flow_method`|`tool`|`cache_hit`),
  `started_at`, `duration_ms`, and the `CallEvent` fields where relevant
  (`model_id`, `provider`, `outcome`, `input_tokens`, `output_tokens`,
  `cost_usd`, `ttft_ms`), `error?` (PII-redacted, same as `LoggingTracer`),
  `attributes` (`JSON`). No raw prompt/completion text — same privacy stance the
  current tracer holds.
- **`trace_scores`** — a deterministic or judge score attached to a session/span.
  `id`, `session_id` (FK), `span_id?`, `name` (`cost_usd`, `tool_compliance`,
  `router_degraded`, or an eval `Criterion`), `data_type`
  (`NUMERIC`|`CATEGORICAL`|`BOOLEAN`), `value_num?`, `value_str?`, `comment?`.
  This is the `score_current_trace` sink, now queryable.
- **`eval_suites`** / **`eval_cases`** — the DB catalog synced from source (see
  below). Case columns mirror `EvalCase` (`task`, `question`, `expected_answer`,
  `expected_tool`, `expected_tool_domain`, `criteria`), plus a `content_hash` for
  incremental re-sync.
- **`eval_runs`** / **`eval_case_results`** — one admin-triggered run and its
  per-case results (`passed`, per-criterion scores, `provider`/`model` served,
  `duration_ms`, `notes`), so the dashboard shows history and drift.

`storages/interface.py` gets `TraceStore`, `SessionStore`, `EvalCatalogStore`,
`EvalRunStore` Protocols; `storages/postgres` implements them; `providers.py`
wires them — the one seam, exactly like `EscalationStore`. Nothing outside
`storages/` imports the concrete classes.

## Instrumentation changes (behind the existing seams)

- **`ai_gateway`** — add `OtelTracer(GatewayTracer)` next to `LoggingTracer` in
  `tracing.py`. `on_attempt` → a `model_attempt` span with the `CallEvent`
  fields; `on_cache_hit` → a `cache_hit` span; `cost_usd` → a NUMERIC score. It
  imports only the OTel API (allowed: base dep, not the tutor-domain packages).
  `get_gateway()` composes `CompositeTracer([LoggingTracer(), OtelTracer()])`,
  dropping `LangfuseCostTracer`. `OtelTracer` is a no-op when OTel isn't
  configured — same keyless contract.
- **`observability/otel.py`** (new) — the SDK setup: a `TracerProvider`
  whose span processor is our custom Postgres exporter (built from a `storages`
  Protocol via `providers.py`, so `observability` — allowed to import
  `storages` — does the wiring, not `ai_gateway`). Re-exports `observe`,
  `score_current_trace`, `update_current_span`, `update_current_observation`,
  `langfuse_callbacks`→`trace_callbacks` with the **same signatures** so call
  sites in `tutor_flow.py`, `router.py`, `evals/runner.py`, `service.py` change
  only their import line. `langfuse_utils.py` is deleted once callers move.
- **Sessions** — `service.py` opens a root span per graph invocation
  (`chat`/`hint`/`solution`), seeded from the request/thread/user context vars
  already in scope, and OTel propagates it down through the flow's `@observe`
  methods and into each gateway call. That parent/child chain is what
  `trace_sessions` + `trace_spans` reconstruct.

## Evaluate: source → DB catalog → admin-run

This is the headline capability Langfuse couldn't give us.

1. **Author in source** (unchanged): `GOLDEN_SET`, `CODE_CRITERIA`,
   `JUDGE_RUBRICS`, `CRITERION_THRESHOLDS` in `evals/`. Source stays the
   single source of truth for *what* a correct answer is — that's code review's
   job, not a UI's.
2. **Sync to DB** — a new `just sync-evals` (mirroring `sync-tools`/`sync-examples`:
   hash each case, upsert only changed rows into `eval_suites`/`eval_cases`). Now
   the dashboard knows the suite exists without importing Python.
3. **Run from the dashboard, against a model the admin picks** — `POST
   /admin/evals/runs` `{suite_id, model?, judge_model?, case_ids?}` kicks off
   `run_golden_set(...)` against **live flows** (the runner already does exactly
   this, concurrently, with per-case tracing). Results stream/persist to
   `eval_runs` + `eval_case_results`. `just eval` and CI keep working — same
   runner, CLI sink instead of DB sink. **Model selection is a required
   feature** — see below.
4. **Read results in `/admin`** — per-run pass rate, per-criterion means vs
   `CRITERION_THRESHOLDS`, failure taxonomy, and a drill-down to each case's
   trace (the eval run *is* a session, so its spans/scores are already captured).

### Model selection (admin picks the model under test)

An admin must be able to run any suite against a **specific model of their
choice**, not just whatever the settings-driven chains resolve to — so a run
answers "is *this* model good enough for this task" before it's promoted into a
production chain.

The runner already supports exactly this: `_single_model_context(model_id)`
(`evals/__main__.py`) pins every task (chat/hint/solution/memory) to one
`"provider:model"` id with **no fallback**, so the chosen model either clears a
case or fails it outright rather than silently falling back to a stronger one.
`EVAL_MODEL` / `EVAL_JUDGE_MODEL` drive this from the CLI today; the admin run
endpoint reuses the same context-building path with `model` / `judge_model` from
the request body.

Where the **selectable list** comes from matters for the import rules: the
tutor-domain packages must not know model *names* (`.claude/rules/architecture.md`).
So the dropdown is populated by a `GET /admin/evals/models` endpoint whose values
originate in `ai_gateway` — the enums/pricing table that already declare every
known `"provider:model"` id (`Model`/`Provider`, `MODEL_PRICING_USD_PER_MILLION`).
The admin picks a string; `evals` passes it through to
`_single_model_context(...)` exactly as it already passes `EVAL_MODEL` — a
pass-through string, never a hardcoded `Model` reference outside `ai_gateway`. Free-text
entry stays allowed (same as `EVAL_MODEL` today) for a model not yet in the enum;
the dropdown is a convenience over the known set. `eval_runs` records the chosen
`model` / `judge_model` so a result is always attributable to the exact model
that produced it (the runner already captures the *served* provider/model per
case via `_ModelCaptureTracer`, which also lands in `eval_case_results`).

Open question flagged for build time: an admin-triggered run executes real model
calls (cost + latency). Gate it behind `get_current_admin` (already the case for
`/admin/*`), and decide whether to bound concurrency/size per run beyond the
existing `EVAL_CONCURRENCY` semaphore.

## Admin API + web

- **API** (`api/admin.py`, same thin-Depends shape as the escalation
  routes):
  - `GET /admin/sessions` (filter by kind/user/date, paged), `GET
    /admin/sessions/{id}` (spans + scores).
  - `GET /admin/traces/spans/{id}` for a single span's detail if needed.
  - `GET /admin/evals/suites`, `GET /admin/evals/suites/{id}/cases`.
  - `GET /admin/evals/models` — selectable `"provider:model"` ids (sourced from
    `ai_gateway`) to populate the model-under-test dropdown.
  - `POST /admin/evals/runs` (`{suite_id, model?, judge_model?, case_ids?}`),
    `GET /admin/evals/runs`, `GET /admin/evals/runs/{id}`.
- **Web** (`web/src/app/admin`, Ant Design, existing `/admin` area): tabs
  **Sessions** (list → waterfall of spans with latency/cost/tokens), **Traces**
  (search/filter, model-attempt outcomes, circuit/fallback view), **Evaluate**
  (suite list → pick model-under-test + optional judge model → Run → results
  with threshold pass/fail + case drill-down).

## Migration plan (phased, keeps the suite green throughout)

Each phase is independently shippable; instrumentation call sites never break
because the `langfuse_utils` function *shapes* are preserved by the OTel module.

1. **Storages + schema.** Add the six tables to `models.py`, the four Protocols
   to `interface.py`, Postgres impls, `providers.py` wiring, `just
   db-makemigration`. Tests: store round-trips on in-memory SQLite.
2. **OTel core + Postgres exporter.** `observability/otel.py`, custom
   span processor → `TraceStore`/`SessionStore`. Keyless/no-op gate + offline
   test. Nothing consumes it yet.
3. **Swap the gateway tracer.** `OtelTracer` in `ai_gateway/tracing.py`;
   `get_gateway()` composes it; delete `LangfuseCostTracer`. Reuse
   `tests/test_gateway_hooks.py` patterns.
4. **Swap the tutor seam.** Point `tutor_flow.py`, `router.py`, `service.py`,
   `evals/runner.py` at the OTel module; open the root session span in
   `service.py`; delete `langfuse_utils.py`.
5. **Eval catalog + run.** `just sync-evals`, `POST /admin/evals/runs`,
   result persistence; keep `just eval`/CI on the same runner.
6. **Admin UI.** Sessions / Traces / Evaluate tabs.
7. **Remove Langfuse.** Drop `langfuse` from `pyproject.toml`, `LANGFUSE_*` from
   `.env*`, `just langfuse-bootstrap` + `ai_tutor/observability/langfuse_monitoring.py`
   + `__main__.py`, and the CI gating around it. Update `docs/ai.md`, `README.md`,
   `CLAUDE.md`. The decision is recorded in
   [ADR 0008](adr/0008-observability-in-app-otel-not-langfuse.md).

## Trade-offs & non-goals

- **We are now running observability infra.** Langfuse gave us dashboards,
  retention, and sampling for free; we take those on. Mitigation: the tables are
  small (no raw text, redacted errors), and we can add retention/rollup later.
  We are explicitly buying *control and integration* at the cost of *build +
  operate*.
- **Not rebuilding Langfuse.** No annotation queues, prompt management, or
  arbitrary metric explorer at launch — just sessions, tracing, and the eval
  loop the product needs.
- **Sampling.** Start capturing everything (volume is low); add head/tail
  sampling as a span-processor config if it grows, without touching call sites.
- **The OTel escape hatch stays.** Because instrumentation is vendor-neutral,
  pointing at an external OTLP backend later is a config change, not a rewrite —
  we are not re-creating the lock-in we're leaving.

## Appendix — phase-1 starting-point sketch

Illustrative, not final. The schema is the source of truth once written, and the
Alembic migration is **autogenerated** from `models.py`, never hand-authored
(`.claude/rules/architecture.md`). Column choices mirror `ToolEscalation`: string
enums + plain `JSON` (no pgvector/native-array quirks) so the same rows work
against the in-memory SQLite engine `tests/conftest.py` uses.

### `src/storages/postgres/models.py` (append)

```python
class TraceSessionKind(StrEnum):
    """What produced a session: a live tutor request, or an eval run."""

    CHAT = "CHAT"
    HINT = "HINT"
    SOLUTION = "SOLUTION"
    EVAL = "EVAL"


class SpanKind(StrEnum):
    GATEWAY_CALL = "GATEWAY_CALL"   # one AIGateway.chat/stream orchestration
    MODEL_ATTEMPT = "MODEL_ATTEMPT" # one provider attempt (a CallEvent)
    FLOW_METHOD = "FLOW_METHOD"     # a TutorFlow @observe method
    TOOL = "TOOL"                   # a bounded tool-loop execution
    TOOL_DOMAIN = "TOOL_DOMAIN"     # tool router Layer 1a domain-candidate vector lookup
    KV_CACHE_HIT = "KV_CACHE_HIT"             # AIGateway.chat's exact-match Redis cache
    SEMANTIC_CACHE_HIT = "SEMANTIC_CACHE_HIT" # escalation's embedding-similarity cache


class ScoreType(StrEnum):
    NUMERIC = "NUMERIC"
    CATEGORICAL = "CATEGORICAL"
    BOOLEAN = "BOOLEAN"


class TraceSession(SQLModel, table=True):
    """One logical interaction — the root every span/score hangs off. Seeded
    from the request/thread/user context already propagated by `middlewares`
    + `pkg.logging_utils`, so a session joins back to the request that made
    it. Roll-up columns (`total_cost_usd`/`total_tokens`/`span_count`) are
    denormalized on session end so the list view needn't aggregate spans."""

    __tablename__ = "trace_sessions"

    id: str = Field(default_factory=uuid7, primary_key=True)
    kind: TraceSessionKind = Field(
        sa_column=Column(String, nullable=False, index=True)
    )
    user_id: int | None = Field(default=None, index=True)
    thread_id: str | None = Field(default=None, index=True)
    request_id: str | None = Field(default=None, index=True)
    eval_run_id: str | None = Field(default=None, index=True)  # set when kind=EVAL
    total_cost_usd: float | None = Field(default=None)
    total_tokens: int | None = Field(default=None)
    span_count: int = Field(default=0)
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    ended_at: datetime | None = Field(default=None)


class TraceSpan(SQLModel, table=True):
    """One span. Carries the `ai_gateway.tracing.CallEvent` fields directly for
    MODEL_ATTEMPT spans; `error` is PII-redacted before store, same stance as
    `LoggingTracer` — no raw prompt/completion text ever lands here."""

    __tablename__ = "trace_spans"

    id: str = Field(default_factory=uuid7, primary_key=True)
    session_id: str = Field(foreign_key="trace_sessions.id", index=True)
    parent_id: str | None = Field(default=None, index=True)
    name: str
    kind: SpanKind = Field(sa_column=Column(String, nullable=False, index=True))
    model_id: str | None = Field(default=None)
    provider: str | None = Field(default=None)
    outcome: str | None = Field(default=None)  # success|failure|skipped_circuit_open
    input_tokens: int | None = Field(default=None)
    output_tokens: int | None = Field(default=None)
    cost_usd: float | None = Field(default=None)
    ttft_ms: float | None = Field(default=None)
    duration_ms: float | None = Field(default=None)
    error: str | None = Field(default=None)
    attributes: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)


class TraceScore(SQLModel, table=True):
    """A deterministic or judge score on a session/span — the sink for what
    `score_current_trace` emits today (`cost_usd`, `tool_compliance`,
    `router_degraded`) plus every eval `Criterion` result, now queryable."""

    __tablename__ = "trace_scores"

    id: str = Field(default_factory=uuid7, primary_key=True)
    session_id: str = Field(foreign_key="trace_sessions.id", index=True)
    span_id: str | None = Field(default=None, index=True)
    name: str = Field(index=True)
    data_type: ScoreType = Field(sa_column=Column(String, nullable=False))
    value_num: float | None = Field(default=None)
    value_str: str | None = Field(default=None)
    comment: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=naive_utcnow)


class EvalSuite(SQLModel, table=True):
    """A named eval suite, synced from source (`GOLDEN_SET`) by `just
    sync-evals`. Source stays the source of truth for *what* is correct; this
    row just lets the dashboard know the suite exists without importing
    Python. `content_hash` drives incremental re-sync, same shape as the tool
    catalog / example bank."""

    __tablename__ = "eval_suites"

    id: str = Field(default_factory=uuid7, primary_key=True)
    name: str = Field(unique=True, index=True)
    description: str | None = Field(default=None)
    content_hash: str
    synced_at: datetime = Field(default_factory=naive_utcnow)


class EvalCaseRow(SQLModel, table=True):
    """One synced `EvalCase`. Columns mirror `evals.runner.EvalCase`;
    `criteria` is a plain `JSON` list of criterion names."""

    __tablename__ = "eval_cases"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="eval_suites.id", index=True)
    case_id: str = Field(index=True)  # the source EvalCase.id
    task: str
    question: str
    expected_answer: str | None = Field(default=None)
    expected_tool: str | None = Field(default=None)
    expected_tool_domain: str | None = Field(default=None)
    criteria: list[str] = Field(sa_column=Column(JSON, nullable=False))
    content_hash: str


class EvalRun(SQLModel, table=True):
    """One admin-triggered run of a suite against a chosen model. `model` /
    `judge_model` record the admin's selection (nullable = the settings-driven
    chains). Aggregates are filled in on completion."""

    __tablename__ = "eval_runs"

    id: str = Field(default_factory=uuid7, primary_key=True)
    suite_id: str = Field(foreign_key="eval_suites.id", index=True)
    triggered_by: int | None = Field(default=None)  # admin user id
    model: str | None = Field(default=None)         # "provider:model" under test
    judge_model: str | None = Field(default=None)
    status: str = Field(default="RUNNING", index=True)  # RUNNING|DONE|ERROR
    passed_count: int | None = Field(default=None)
    total_count: int | None = Field(default=None)
    criterion_means: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    started_at: datetime = Field(default_factory=naive_utcnow, index=True)
    ended_at: datetime | None = Field(default=None)


class EvalCaseResult(SQLModel, table=True):
    """Per-case outcome of a run. `provider`/`model` are the *served* model
    (from `_ModelCaptureTracer`), which can differ from the run's requested
    `model` when no single model was pinned."""

    __tablename__ = "eval_case_results"

    id: str = Field(default_factory=uuid7, primary_key=True)
    run_id: str = Field(foreign_key="eval_runs.id", index=True)
    case_id: str = Field(index=True)
    session_id: str | None = Field(default=None)  # the trace_sessions row for drill-down
    passed: bool
    scores: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    provider: str | None = Field(default=None)
    model: str | None = Field(default=None)
    duration_ms: float | None = Field(default=None)
    notes: str | None = Field(default=None)
```

### `src/storages/interface.py` (append — Protocols only, backends live in `postgres/`)

```python
class SessionStore(Protocol):
    """Write/read `trace_sessions`. Opened by the root span in
    `api.service`; the OTel span processor updates roll-ups on end."""

    async def create(self, session: TraceSession) -> TraceSession: ...
    async def finish(
        self, session_id: str, *, ended_at: datetime,
        total_cost_usd: float | None, total_tokens: int | None, span_count: int,
    ) -> None: ...
    async def list(
        self, *, kind: TraceSessionKind | None = None, user_id: int | None = None,
        limit: int, offset: int,
    ) -> tuple[Sequence[TraceSession], bool]: ...
    async def get(self, session_id: str) -> TraceSession | None: ...


class TraceStore(Protocol):
    """Bulk-append spans/scores (the OTel Postgres exporter's write path) and
    read them back for a session's waterfall."""

    async def add_spans(self, spans: Sequence[TraceSpan]) -> None: ...
    async def add_scores(self, scores: Sequence[TraceScore]) -> None: ...
    async def spans_for_session(self, session_id: str) -> Sequence[TraceSpan]: ...
    async def scores_for_session(self, session_id: str) -> Sequence[TraceScore]: ...


class EvalCatalogStore(Protocol):
    """Backs `just sync-evals`: upsert suites/cases by `content_hash`
    (re-embed nothing — evals aren't embedded — just diff + write), and read
    the catalog for the dashboard. Same incremental-sync shape as
    `ToolCatalogStore`/`FewShotExampleStore`."""

    async def upsert_suite(self, suite: EvalSuite, cases: Sequence[EvalCaseRow]) -> None: ...
    async def list_suites(self) -> Sequence[EvalSuite]: ...
    async def cases_for_suite(self, suite_id: str) -> Sequence[EvalCaseRow]: ...


class EvalRunStore(Protocol):
    """Backs `POST /admin/evals/runs` + the results views."""

    async def create_run(self, run: EvalRun) -> EvalRun: ...
    async def finish_run(
        self, run_id: str, *, status: str, passed_count: int, total_count: int,
        criterion_means: dict[str, float], ended_at: datetime,
    ) -> None: ...
    async def add_result(self, result: EvalCaseResult) -> None: ...
    async def list_runs(
        self, *, suite_id: str | None = None, limit: int, offset: int,
    ) -> tuple[Sequence[EvalRun], bool]: ...
    async def get_run(self, run_id: str) -> EvalRun | None: ...
    async def results_for_run(self, run_id: str) -> Sequence[EvalCaseResult]: ...
```

Then, per the DI rule: implement each in `storages/postgres/store.py`, wire in
`storages/providers.py` (FastAPI `Depends` callables for the admin routes; a
plain callable for the OTel exporter's non-request write path, mirroring
`get_chat_cache_store`). Nothing outside `storages/` imports the concrete
classes.
