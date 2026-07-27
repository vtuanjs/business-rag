"""App-policy settings — how each capability maps to a model tier.

`RagSettings`: the gateway (`ai_gateway.settings.Settings`) only knows about
generic model tiers and their fallback chains — it has no notion of "chat" or
"contextualize". Mapping those RAG capabilities onto tiers is app policy, so
it lives here, in a neutral top-level module every consumer already imports
(`agents`, `api`, `evals`, `ingestion`, `modules`, `retrieval`, `tools`).

Orchestrator connection/throttling config (`HatchetSettings`) is *not* here —
it's owned by its consumer, `orchestrator.settings`, so that package stays
standalone without a dependency back on this one (ADR 0020).
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.guardrails import GuardrailName
from ai_gateway.model_tier import ModelChainName, ModelTier
from ai_gateway.models import estimate_tokens
from ai_gateway.settings import get_settings as get_gateway_settings
from ai_gateway.weight_resolver import escalate_for_input_size
from storages.postgres.settings import get_storage_settings
from task_type import TaskType


def _psycopg_dsn_from(database_url: str) -> str:
    """The plain-psycopg form of an SQLAlchemy `+asyncpg` DSN, same database.

    LangGraph's checkpointer talks to Postgres through psycopg directly, which
    rejects the `postgresql+asyncpg://` scheme SQLAlchemy uses — so the driver
    suffix is stripped while the host/port/database are kept verbatim. This is
    what lets the checkpoint tables live in the *same* database as the ORM
    tables (`DATABASE_URL`) with no second URL to keep in sync."""
    scheme, sep, rest = database_url.partition("://")
    base_scheme = scheme.split("+", 1)[0]
    return f"{base_scheme}{sep}{rest}"


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # How much model strength each task needs. Drives which tier chain (and
    # therefore fallback order) a task resolves to. Configurable via env,
    # e.g. TASK_WEIGHTS='{"chat": "heavy"}'.
    task_weights: dict[TaskType, ModelTier] = Field(
        default_factory=lambda: {
            TaskType.CHAT: ModelTier.STANDARD,
            # Judging demands more than generating: default STANDARD. To
            # avoid self-preference bias, point this at a different model
            # family than the task under evaluation, e.g.
            # TASK_MODEL_CHAINS='{"judge": ["anthropic:claude-sonnet-5"]}'.
            TaskType.JUDGE: ModelTier.STANDARD,
            # Summarizing already-generated conversation is a compression
            # task, not a generation one: LIGHT is plenty.
            TaskType.MEMORY: ModelTier.LIGHT,
            # Layer-1 intent routing is a fast, high-throughput
            # classification task (pick one domain id), not a generation one —
            # LIGHT is plenty, matching the spec's "fast, cost-efficient"
            # router model.
            TaskType.ROUTER: ModelTier.LIGHT,
            # One cheap call per chunk at ingestion time — LIGHT keeps
            # ingesting a large document affordable.
            TaskType.CONTEXTUALIZE: ModelTier.LIGHT,
            # Figure captioning needs a vision-capable model; the gateway
            # narrows any chain to vision-capable candidates automatically
            # once an image block is in the prompt, so STANDARD is plenty.
            TaskType.CAPTION: ModelTier.STANDARD,
            # Extracting named entities + relations per chunk is a
            # multi-item structured-output task — STANDARD, one tier above
            # the single-field CONTEXTUALIZE extraction.
            TaskType.ENTITY_EXTRACTION: ModelTier.STANDARD,
            # Query rewriting/decomposition + a short hypothetical passage —
            # a fast, cheap generation task on the critical retrieval path;
            # LIGHT keeps the added per-search latency/cost small.
            TaskType.QUERY_EXPANSION: ModelTier.LIGHT,
            TaskType.DOC_EXPANSION: ModelTier.LIGHT,
            # Rewriting two already-short descriptions into one — LIGHT is
            # plenty, same reasoning as CONTEXTUALIZE/DOC_EXPANSION.
            TaskType.ENTITY_MERGE: ModelTier.LIGHT,
        }
    )

    # Output-length cap per task, forwarded to ModuleConfig.max_tokens ->
    # AIGateway.chat(max_tokens=...). None/absent -> provider default
    # (uncapped). CHAT/MEMORY are tuned separately in agents.context.RagContext
    # (per-invocation overridable there); the tasks here are infra-only, so a
    # flat settings default is enough. Sized to the task's real output shape,
    # not the chat/memory numbers: JUDGE/ROUTER/CONTEXTUALIZE are short,
    # structured, single-field-ish outputs; ENTITY_EXTRACTION emits a list of
    # entities+relations per chunk, so it gets more room. Configurable via
    # env, e.g. TASK_MAX_TOKENS='{"judge": 1024}'.
    task_max_tokens: dict[TaskType, int] = Field(
        default_factory=lambda: {
            TaskType.JUDGE: 512,
            TaskType.ROUTER: 256,
            TaskType.CONTEXTUALIZE: 200,
            TaskType.CAPTION: 300,
            TaskType.ENTITY_EXTRACTION: 1024,
            # A few short alternate queries + one paragraph-ish HyDE passage.
            TaskType.QUERY_EXPANSION: 400,
            # Up to ~5 short questions + a handful of synonym terms.
            TaskType.DOC_EXPANSION: 400,
            # A combined 1-3 sentence description.
            TaskType.ENTITY_MERGE: 300,
        }
    )

    # Per-task model chain overrides, take precedence over the tier
    # resolution above for a task that needs something bespoke. Configurable
    # via env, e.g. TASK_MODEL_CHAINS='{"chat": ["ollama:qwen3:4b"]}'.
    #
    # ROUTER and MEMORY each need a bespoke chain rather than a shared tier,
    # but the concrete "<provider>:<model>" ids they name live in the gateway
    # (`Settings.model_chains`, keyed by `ModelChainName.ROUTER`/`.MEMORY`
    # alongside every other chain there) so no feature-layer file references
    # a Model/Provider name — see the architecture rule "feature libraries
    # must not know model names at all". MEMORY was split out of the LIGHT
    # tier it used to share with ROUTER/CONTEXTUALIZE/QUERY_EXPANSION/
    # DOC_EXPANSION: a lossy summary fold has no downstream retrieval step to
    # recover a dropped fact from (unlike a weak router or contextualize
    # call), so its chain leads with a stronger model than LIGHT's own lead
    # (see `_default_model_chains`'s MEMORY docstring) without paying
    # STANDARD's full cost floor. This dict just maps each owning TaskType
    # onto its chain; a TASK_MODEL_CHAINS env override still wins.
    task_model_chains: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.ROUTER: get_gateway_settings().model_chains[ModelChainName.ROUTER],
            TaskType.MEMORY: get_gateway_settings().model_chains[ModelChainName.MEMORY],
        }
    )

    # An explicit *raw* tool-name override, per task — a narrow escape hatch
    # from routing, not a domain allowlist. `tools.router.ToolRouter`
    # always runs full 2-layer routing across every synced `ToolDomain`
    # (Layer 1a/1b pick the domain, Layer 2 narrows within it) unless a task
    # lists explicit raw tool names here, in which case routing is bypassed
    # entirely and exactly those names are bound instead — used by the
    # offline test suite and any caller that wants to pin specific tools
    # without paying for a routing round-trip. `search_documents` is bound
    # unconditionally by `ToolRouter` on every call either way. Configurable
    # via env, e.g. TASK_TOOLS='{"chat": ["query_data"]}'.
    task_tools: dict[TaskType, list[str]] = Field(default_factory=dict)

    # Which guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run
    # on each task's input; tasks not listed get none. Configurable via
    # env, e.g.
    # TASK_GUARDRAILS='{"chat": ["pii_redactor"]}'.
    task_guardrails: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
        }
    )

    # Input size (estimated tokens — see ai_gateway.models.estimate_tokens's
    # chars/4 heuristic, the same one the gateway itself uses to narrow a
    # chain by context window) at/above which a task's weight escalates one
    # tier (e.g. a LIGHT contextualize call with a huge chunk runs on
    # STANDARD instead). 1000 tokens ~= the prior 4000-char threshold.
    # Configurable via env: WEIGHT_ESCALATION_TOKEN_THRESHOLD.
    weight_escalation_token_threshold: int = 1000

    # Hard budget on the main chat loop's Reason -> Act -> Observe rounds
    # (agents.graph's bounded ReAct loop); past it, the model must answer
    # from what it already has. Prevents runaway tool loops. Configurable
    # via env: MAX_TOOL_ROUNDS.
    max_tool_rounds: int = 4

    # Before accepting a tool-loop round's tool-call-free reply as the
    # turn's final answer, run `tools.router.ToolRouter.verify_and_route` to
    # judge whether it actually satisfies the request — catches the loop
    # stopping one round early (e.g. a query needing two domains' tools
    # where only the first one ran and the model, having an answer in hand,
    # didn't think to keep going). One extra LLM round-trip per check, not
    # two: the same call both judges completeness and, if incomplete, picks
    # the next domain, so a rejection doesn't pay for a separate re-classify
    # call afterward (`modules.router.RouterOutput.complete`). Only runs
    # when this turn's 2-layer domain routing has actually confirmed a
    # domain at least once — a plain conversational or search_documents-only
    # reply, or a task pinned to explicit raw tool names (routing bypassed
    # entirely), pays no extra latency. A rejection doesn't retry
    # indefinitely: it shares the same `max_tool_rounds` budget as tool-call
    # rounds. Configurable via env: VERIFY_ANSWER_ENABLED.
    verify_answer_enabled: bool = True

    # 2-layer tool routing (tools.router.ToolRouter) always runs when a task
    # isn't pinned to explicit tool names — there's no disable switch.
    # Layer 1 (`RouterModule`) confirms one domain out of every enabled one,
    # read with a plain `SELECT` — the taxonomy is a handful of domains, so
    # embedding-ranking it only ever returned all of them. Once a domain is
    # confirmed, Layer 2 embeds the query and ranks *that domain's* tools by
    # MAX similarity across each tool's exemplars (`ai_tool_exemplars`),
    # narrowing to the top `tool_retrieval_limit` bound directly to the model.
    # That catalog is populated by `just sync-tools`. On any uncertainty —
    # no enabled domains, Layer 1 confirms nothing, or Layer 2 finds nothing
    # within a confirmed domain — the router binds only `search_documents`
    # (see `ToolRouter`'s module docstring for the two degraded cases) rather
    # than rebinding every domain's raw tools. `tool_retrieval_limit` is the
    # one that has to scale: a single domain may hold hundreds of tools, and
    # exemplar ranking is what keeps the right one in this fixed-size slice.
    # Configurable via env: TOOL_RETRIEVAL_LIMIT.
    tool_retrieval_limit: int = 5

    # Minimum Layer-1b router self-confidence (RouterOutput.confidence, 0-1)
    # for a vector-narrowed candidate domain to be confirmed. Below it (or on
    # a null/hallucinated domain id, or a gateway error), the router treats
    # the request as having no supported tool domain — it binds only
    # `search_documents` and injects `tools.router.
    # CATEGORY_NOT_SUPPORTED_NOTICE` into the model's context, rather than
    # forcing a routine tool onto a hard/unusual/multi-domain question.
    # Configurable via env: ROUTER_CONFIDENCE_THRESHOLD.
    router_confidence_threshold: float = 0.6

    # Fallback ceiling on the "recent" verbatim window's message *count* (see
    # agents.memory.condense_history) — not the primary fold trigger
    # (recent_history_token_budget is). Guards against unbounded growth on
    # threads whose messages are individually small enough to never trip the
    # token budget on their own. 0 disables it (token budget alone governs).
    # Configurable via env: KEEP_RECENT_TURNS.
    keep_recent_turns: int = 40

    # Token budget (ai_gateway.models.estimate_tokens's chars/4 heuristic) on
    # the "recent" verbatim window condense_history keeps — the primary,
    # dynamic fold trigger: fold cadence tracks actual content size instead
    # of a fixed turn count, so a handful of unusually long messages (a big
    # pasted question, a huge tool result) folds sooner, and a run of
    # short chat lines can stay verbatim longer. Raised from 4000: at 4000,
    # a thread with a few pasted documents/tool results folded within 1-2
    # turns, forcing MEMORY to compress detail-dense content aggressively
    # and often before there was much redundancy worth compressing. 8000
    # keeps more of a thread verbatim (exact wording, not a lossy summary)
    # before the first fold, trading a larger prompt for fewer/later folds.
    # Configurable via env: RECENT_HISTORY_TOKEN_BUDGET.
    recent_history_token_budget: int = 8000

    # Hard per-thread length cap (conversation tokens — the same Human+AI
    # estimate the UI's context ring shows, `RagState.total_tokens_used`).
    # Once a thread's accumulated conversation crosses this, a new turn is
    # refused with a `thread_full` SSE event (carrying a carry-over summary)
    # instead of being answered, so a conversation stays a few focused
    # follow-ups rather than an endless thread (by design — a fresh question
    # belongs in a fresh chat, where retrieval isn't diluted by unrelated
    # history). Complements recent_history_token_budget rather than replacing
    # it: that one *summarizes* mid-thread to keep the prompt bounded, this one
    # *ends* the thread. Keep it above recent_history_token_budget (8000) so a
    # thread still folds a few times before it fills — set below it and the
    # in-thread summarizer could never fire (dead config). 0 disables the cap
    # (unbounded threads). Configurable via env: MAX_THREAD_TOKENS.
    max_thread_tokens: int = 20000

    @property
    def checkpoint_database_url(self) -> str:
        """Plain psycopg DSN for the LangGraph checkpoint tables
        (langgraph-checkpoint-postgres uses psycopg directly, not SQLAlchemy).

        Not an env var of its own — it's derived from storages' DATABASE_URL
        (an SQLAlchemy "+asyncpg" DSN) with the driver suffix stripped, so the
        checkpoint tables live in the *same* database as the ORM tables with
        nothing extra to configure or keep in sync. Alembic autogenerate
        ignores the langgraph-owned tables (`alembic/env.py`'s
        `_LANGGRAPH_CHECKPOINT_TABLES`), so co-locating them produces no
        spurious drop migrations."""
        return _psycopg_dsn_from(get_storage_settings().database_url)

    # Dedicated embedding model for RAG document/figure chunks — distinct from
    # ai_gateway.embeddings' default chain (used by the tool/example/criteria
    # catalogs, 384-dim) since chunk embeddings use a larger model at a
    # different (1024) dimension (see
    # storages.postgres.models.RAG_EMBEDDING_DIM). bge-m3 is multilingual
    # (100+ languages incl. Vietnamese/Japanese/Chinese) — the reason it's the
    # default over an English-centric model like nomic-embed-text — and
    # symmetric, so no query/document task prefix is applied (unlike nomic).
    # It pairs with the bge-reranker-v2-m3 reranker, keeping retrieval and
    # reranking linguistically consistent.
    #
    # A single model, NOT a chain: every model has its own vector space (and
    # often its own dimension), so falling through to a second one would score
    # queries against a corpus indexed by the first — silently, since a
    # mismatched space still returns ranked results. The corpus is embedded
    # once at ingest and can't follow a per-call fallback, so there is nothing
    # a second entry could correctly do. Changing this value means re-ingesting
    # the corpus; changing it to a different *dimension* additionally means
    # updating RAG_EMBEDDING_DIM + the pgvector migrations in lockstep and
    # rebuilding the DB. Configurable via env: RAG_EMBEDDING_MODEL.
    rag_embedding_model: str = "huggingface_embed:BAAI/bge-m3"

    # Cross-encoder reranker model used by retrieval.rerank after RRF fusion.
    # Configurable via env: RERANKER_MODEL.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Graph retrieval (ADR 0017): the third retrieval channel in
    # `search_documents`, alongside dense + sparse. Matches the query to
    # nearest knowledge-graph entities, expands `graph_retrieval_hops` over
    # their relations, and pulls the chunks those entities were extracted from
    # — recall on multi-hop questions. `graph_retrieval_enabled=False` skips
    # the channel entirely (retrieval falls back to plain dense+sparse), so it
    # can be A/B'd via the experiments infra. Configurable via env:
    # GRAPH_RETRIEVAL_ENABLED / GRAPH_RETRIEVAL_ENTITY_LIMIT /
    # GRAPH_RETRIEVAL_HOPS / GRAPH_RETRIEVAL_CHUNK_LIMIT.
    graph_retrieval_enabled: bool = True
    graph_retrieval_entity_limit: int = 10
    graph_retrieval_hops: int = 1
    graph_retrieval_chunk_limit: int = 20
    # Bridge entities sharing a normalized (name, type) across documents, so a
    # multi-hop chain can traverse a fact split across separate uploads (ADR
    # 0017). Off restricts expansion to within a single document's own graph.
    # Cross-document reached chunks are still ACL-filtered — a bridge never
    # leaks a document the caller can't see. Env: GRAPH_RETRIEVAL_CROSS_DOCUMENT.
    graph_retrieval_cross_document: bool = True
    # Fuzzy entity resolution (ADR 0017 follow-up): in addition to the exact
    # normalized-(name,type) bridge above, also bridge entities whose *embeddings*
    # are within `graph_retrieval_fuzzy_threshold` cosine similarity — catching
    # spelling/format variants ("Alice Smith" ≈ "A. Smith") the exact match
    # misses. Off by default: it risks false merges (two distinct entities with
    # similar descriptions) and costs a nearest-entity scan per frontier node,
    # so it's opt-in and the threshold wants tuning per corpus. Env:
    # GRAPH_RETRIEVAL_FUZZY / GRAPH_RETRIEVAL_FUZZY_THRESHOLD.
    graph_retrieval_fuzzy: bool = False
    graph_retrieval_fuzzy_threshold: float = 0.85

    # Query transformation (retrieval-time, modules.query_expansion): rewrite/
    # decompose the search query into alternates and draft a hypothetical
    # answer passage (HyDE), then dense-search each in addition to the original
    # and fuse everything — recall lift on under-specified or multi-part
    # questions. One extra LIGHT LLM call per search (best-effort: a failure
    # falls back to the original query alone). `query_expansion_max_queries`
    # caps how many alternates are used; `hyde_enabled` toggles the
    # hypothetical-passage query. Env: QUERY_EXPANSION_ENABLED /
    # QUERY_EXPANSION_MAX_QUERIES / HYDE_ENABLED.
    query_expansion_enabled: bool = True
    query_expansion_max_queries: int = 3
    hyde_enabled: bool = True

    # Document expansion / Doc2Query (ingestion-time, ingestion.expand): one
    # cheap LLM call per chunk generates the questions a user might ask that the
    # chunk answers, plus synonyms/abbreviations, concatenated into the chunk's
    # *embedded* text and full-text index (`context_header || expansion ||
    # text`) — widening recall when a user's colloquial wording shares no terms
    # with terse/academic source prose. Excluded from the reranker input and the
    # text shown to the user (those see only `context_header + text`), so it
    # never distorts scoring or display. On by default; best-effort per chunk
    # (a failure leaves that chunk unexpanded, never aborts the file). It is not
    # part of the content hash (LLM output is non-deterministic, like
    # `context_header`/entities), so toggling it takes effect on the next real
    # re-ingest of a file, not a no-op hash re-check. `doc_expansion_max_questions`
    # caps how many generated questions are kept. Env: DOC_EXPANSION_ENABLED /
    # DOC_EXPANSION_MAX_QUESTIONS.
    doc_expansion_enabled: bool = True
    doc_expansion_max_questions: int = 5

    # Content-addressed reuse of ingestion's per-chunk/per-figure LLM output
    # (`chunk_artifacts`, ADR 0023): with it on, re-ingesting a corrected
    # document only pays for the chunks whose text actually changed instead of
    # re-running enrich + expand + entities (+ figure captions) over the whole
    # file. On by default — the file-level `content_hash` alone makes a
    # one-paragraph correction cost the same as a fresh upload. Turn it off to
    # force every pass to re-derive: the only reasons to are A/B'ing a prompt
    # or model change whose effect the cache would otherwise mask on already-
    # ingested text, or reproducing a bug in a pass. Env:
    # INGESTION_ARTIFACT_CACHE_ENABLED.
    ingestion_artifact_cache_enabled: bool = True

    # Per-channel candidate caps for `search_documents` (tools.documents.search).
    # `retrieval_dense_limit`/`retrieval_sparse_limit` bound how many rows each
    # dense (incl. every expansion query) and sparse search returns before RRF
    # fusion; `retrieval_rerank_candidates` caps how many *fused* candidates
    # reach the cross-encoder; `retrieval_rerank_top_k` is how many of those it
    # narrows to (the passages the model sees). These are the main latency
    # levers: the cross-encoder rerank is CPU-bound and its cost scales linearly
    # with the candidate volume fed to it, so lowering them trades recall for
    # speed. Config, not hardcoded, so they can be tuned per corpus against
    # `just eval-retrieval` without a code change. Env: RETRIEVAL_DENSE_LIMIT /
    # RETRIEVAL_SPARSE_LIMIT / RETRIEVAL_RERANK_CANDIDATES /
    # RETRIEVAL_RERANK_TOP_K.
    #
    # `retrieval_rerank_candidates` exists because the per-channel caps alone do
    # *not* bound the reranker's input: query expansion adds one dense search
    # per expanded query, so the fused list grows with
    # `query_expansion_max_queries`/`hyde_enabled` rather than staying at
    # dense+sparse+graph. Retrieve wide, rerank narrow — RRF has already ranked
    # the candidates, so the cross-encoder only needs to reorder the plausible
    # head, and scoring a long tail it will never return is pure latency. Set
    # to 0 to rerank the whole fused list (the prior behavior).
    retrieval_dense_limit: int = 20
    retrieval_sparse_limit: int = 20
    retrieval_rerank_candidates: int = 30
    retrieval_rerank_top_k: int = 5

    # Retrieval confidence gating: when set, and a real cross-encoder rerank
    # ran, if the top result's relevance score is below this the search result
    # handed to the model is prefixed with a caution note (so it hedges /
    # abstains rather than confidently answering from a weak match) and a
    # `retrieval_low_confidence` trace score is emitted. `None` disables it —
    # the default, because the right threshold is on the reranker's own score
    # scale and must be tuned from observed `retrieval_confidence` scores;
    # enabling it blindly could make the model over-hedge. The note never
    # *drops* passages, so a mis-set threshold degrades gracefully. Env:
    # RETRIEVAL_MIN_CONFIDENCE (e.g. 0.3).
    retrieval_min_confidence: float | None = None

    # Origins allowed to call this API cross-origin with credentials (the
    # refresh-token cookie, the Authorization header) — the web UI is always
    # a separate origin from this backend, e.g. local/docker-compose.yml's
    # "app" profile (web on :8000, backend on :3000; see web/src/lib/config.js)
    # and dev mode (`just web-dev` on :8000, `just dev` on :3000). REQUIRED —
    # no default on purpose: a localhost fallback would let a deployed API
    # silently reject its own web UI's browser calls. JSON list, e.g.
    # CORS_ALLOWED_ORIGINS='["https://rag.example.com"]'.
    cors_allowed_origins: list[str] = Field(min_length=1)

    def model_chain_for(self, task: TaskType, input_chars: int = 0) -> list[str] | None:
        if task in self.task_model_chains:
            return self.task_model_chains[task]
        tier = self.task_weights.get(task)
        if tier is None:
            return None
        tier = escalate_for_input_size(
            tier, estimate_tokens(input_chars), self.weight_escalation_token_threshold
        )
        # `tier` (a ModelTier) hashes/compares equal to the ModelChainName
        # member of the same name (both are plain-str enums) — see
        # ModelChainName's docstring — so it looks itself up directly.
        return get_gateway_settings().model_chains.get(tier)

    def tools_for(self, task: TaskType) -> list[str]:
        return self.task_tools.get(task, [])

    def guardrails_for(self, task: TaskType) -> list[str]:
        return self.task_guardrails.get(task, [])


@lru_cache
def get_settings() -> RagSettings:
    return RagSettings()
