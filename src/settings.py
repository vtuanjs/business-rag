"""App-policy settings — the source of truth for this app's own env.

`RagSettings`: how each capability maps to a model tier. The gateway
(`ai_gateway.settings.Settings`) only knows about generic model tiers and
their fallback chains — it has no notion of "chat" or "contextualize".
Mapping those RAG capabilities onto tiers is app policy, so it lives here.

`HatchetSettings`: how the orchestrator connects and what it throttles
(ADR 0020). A separate class rather than more fields on `RagSettings`
because none of it is tier/model policy, but the same module because env
configuration for this app is declared in one place — `orchestrator/`
reads these rather than reaching into `os.environ` itself.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_gateway.guardrails import GuardrailName
from ai_gateway.model_tier import ModelChainName, ModelTier
from ai_gateway.models import estimate_tokens
from ai_gateway.settings import get_settings as get_gateway_settings
from ai_gateway.weight_resolver import escalate_for_input_size
from task_type import TaskType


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
        }
    )

    # Per-task model chain overrides, take precedence over the tier
    # resolution above for a task that needs something bespoke. Configurable
    # via env, e.g. TASK_MODEL_CHAINS='{"chat": ["ollama:qwen3:4b"]}'.
    #
    # ROUTER needs a bespoke chain rather than a shared tier, but the
    # concrete "<provider>:<model>" ids it names live in the gateway
    # (`Settings.model_chains`, keyed by `ModelChainName.ROUTER` alongside
    # every other chain there) so no feature-layer file references a
    # Model/Provider name — see the architecture rule "feature libraries must
    # not know model names at all". This dict just maps the owning TaskType
    # onto it; a TASK_MODEL_CHAINS env override still wins.
    task_model_chains: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.ROUTER: get_gateway_settings().model_chains[ModelChainName.ROUTER],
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
    # via env, e.g. TASK_TOOLS='{"chat": ["query_business_data"]}'.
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

    # 2-layer tool routing (tools.router.ToolRouter) always runs
    # when a task is granted *domain* tool names — there's no disable switch.
    # Layer 1a embeds the query and narrows the allowed domains to the top
    # `domain_retrieval_limit` candidates by MAX similarity across each domain's
    # example queries (`ai_tool_domain_exemplars`); Layer 1b (`RouterModule`)
    # then confirms one of those candidates. Once a domain is confirmed, Layer 2
    # embeds the query again and ranks the confirmed domain's tools by MAX
    # similarity across each tool's exemplars (`ai_tool_exemplars`), narrowing
    # to the top `tool_retrieval_limit` raw tools bound directly to the model.
    # Both catalogs are populated by `just sync-tools`. On any uncertainty —
    # Layer 1a finds no candidates, Layer 1b confirms nothing, or Layer 2 finds
    # nothing within a confirmed domain — the router binds only
    # `search_documents` (see `ToolRouter`'s module docstring for the two
    # degraded cases) rather than rebinding every domain's raw tools.
    # `domain_retrieval_limit` is the size of the candidate set Layer 1b's LLM
    # reads, so it can't scale with the total domain count — exemplar ranking
    # (not the limit) is what keeps the correct domain in this fixed-size slice
    # as the taxonomy grows to dozens of domains. Configurable via env:
    # DOMAIN_RETRIEVAL_LIMIT / TOOL_RETRIEVAL_LIMIT.
    domain_retrieval_limit: int = 8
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
    # short chat lines can stay verbatim longer. Configurable via
    # env: RECENT_HISTORY_TOKEN_BUDGET.
    recent_history_token_budget: int = 4000

    # Plain psycopg DSN for the LangGraph checkpoint tables
    # (langgraph-checkpoint-postgres uses psycopg directly, not SQLAlchemy) —
    # separate from storages' DATABASE_URL (an SQLAlchemy "+asyncpg" DSN for
    # the ORM-backed User/ChatThreadOwner tables) even though both point at
    # the same Postgres instance by default. Defaults to the docker-compose
    # Postgres from `just up`. Configurable via env: CHECKPOINT_DATABASE_URL.
    checkpoint_database_url: str = "postgresql://rag:rag@localhost:5433/rag"

    # Dedicated embedding model chain for RAG document/figure chunks —
    # distinct from ai_gateway.embeddings' default chain (used by the tool/
    # example/criteria catalogs, 384-dim) since chunk embeddings use a larger
    # model at a different dimension (see
    # storages.postgres.models.RAG_EMBEDDING_DIM). nomic-embed-text-v1.5 is
    # asymmetric — ai_gateway.embeddings applies its "search_document: "/
    # "search_query: " task prefixes automatically, keyed off this model name.
    # Configurable via env: RAG_EMBEDDING_MODEL_CHAIN.
    rag_embedding_model_chain: list[str] = Field(
        default_factory=lambda: ["huggingface_embed:nomic-ai/nomic-embed-text-v1.5"]
    )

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

    # Per-channel candidate caps for `search_documents` (tools.documents.search).
    # `retrieval_dense_limit`/`retrieval_sparse_limit` bound how many rows each
    # dense (incl. every expansion query) and sparse search returns before RRF
    # fusion; `retrieval_rerank_top_k` is how many fused candidates the
    # cross-encoder narrows to (the passages the model sees). These are the main
    # latency levers: the cross-encoder rerank is CPU-bound and its cost scales
    # with the fused candidate volume these caps feed it, so lowering them trades
    # recall for speed. Config, not hardcoded, so they can be tuned per corpus
    # against `just eval-retrieval` without a code change. Env:
    # RETRIEVAL_DENSE_LIMIT / RETRIEVAL_SPARSE_LIMIT / RETRIEVAL_RERANK_TOP_K.
    retrieval_dense_limit: int = 20
    retrieval_sparse_limit: int = 20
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
    # and dev mode (`just web-dev` on :8000, `just dev` on :3000). Configurable
    # via env, e.g. CORS_ALLOWED_ORIGINS='["https://rag.example.com"]'.
    cors_allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8000"])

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


class HatchetSettings(BaseSettings):
    """Orchestrator connection + throttling policy (ADR 0020). Read by
    `orchestrator/`, which is the only package that imports `hatchet_sdk`."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Minted by `just hatchet-token`. Empty falls back to a fabricated
    # local-dev token pointing at `just up`'s engine (see
    # `orchestrator.client`) purely so imports and the offline test suite
    # work with no engine; it is not a working credential, and the embedded
    # worker deliberately refuses to start without a real one rather than
    # retry-looping against an engine it can never authenticate to.
    hatchet_client_token: str = ""
    # Overrides the engine address carried in the token's own claims. Only
    # needed where the client can't reach the engine at the address the
    # engine broadcasts — e.g. the containerized backend under `just up-app`
    # (hatchet:7077 on the compose network, not the token's localhost:7077).
    hatchet_client_host_port: str = ""
    # gRPC TLS strategy: "none" (plaintext) matches the local hatchet-lite
    # engine, which runs insecure (`SERVER_GRPC_INSECURE`) — the default here
    # so `just up` works out of the box. A TLS-terminated production engine
    # sets this to "tls" via env.
    hatchet_client_tls_strategy: str = "none"
    # Engine gRPC + dashboard/API addresses baked into the fabricated local-dev
    # token (`orchestrator.client._dev_token`) when HATCHET_CLIENT_TOKEN is
    # unset. Only ever used offline — a real token carries its own address in
    # its claims — but kept in env so it tracks the compose engine
    # (`local/docker-compose.yml`'s hatchet-lite) rather than being hardcoded.
    hatchet_dev_grpc_address: str = "localhost:7077"
    hatchet_dev_server_url: str = "http://localhost:8888"
    # Chat turns one user may start per minute. The one-turn-at-a-time rule
    # is a separate, deliberately non-configurable concurrency key — 0 here
    # would be a kill switch, not a relaxation. Admin-triggered eval runs are
    # exempt from both (`evals.tasks`).
    hatchet_chat_rate_limit: int = 10
    # Whether `HatchetInstrumentor` also ships the app's custom spans
    # (`@observe` flow methods, `model_attempt`, tools, retrieval) to the
    # Hatchet engine's own OTLP collector, so they enrich the dashboard's
    # per-run Traces waterfall instead of it showing only engine-generated
    # spans. On by default — this is what makes a chat turn traceable in the
    # Hatchet UI. Independent of the separate Jaeger export
    # (`OTEL_EXPORTER_OTLP_ENDPOINT`): a span can go to both, one, or neither.
    hatchet_otel_collector_enabled: bool = True


@lru_cache
def get_hatchet_settings() -> HatchetSettings:
    return HatchetSettings()
