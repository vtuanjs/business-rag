"""Tutor-specific settings: how each capability maps to a model tier.

The gateway (`ai_gateway.settings.Settings`) only knows about generic model
tiers and their fallback chains — it has no notion of "chat", "hint", or
"solution". Mapping those tutor capabilities onto tiers is tutor policy, so
it lives here instead.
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


class TutorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # How much model strength each task needs. Drives which tier chain (and
    # therefore fallback order) a task resolves to. Configurable via env,
    # e.g. TASK_WEIGHTS='{"hint": "light"}'.
    task_weights: dict[TaskType, ModelTier] = Field(
        default_factory=lambda: {
            # Hints look easy but are pedagogically subtle (progressive,
            # answer-not-revealed) — a weak LIGHT model tends to leak the
            # answer or misorder the hints, so hint generation runs on the
            # STANDARD tier.
            TaskType.HINT: ModelTier.STANDARD,
            TaskType.CHAT: ModelTier.STANDARD,
            TaskType.SOLUTION: ModelTier.HEAVY,
            # Judging demands more than generating: default STANDARD. To
            # avoid self-preference bias, point this at a different model
            # family than the task under evaluation, e.g.
            # TASK_MODEL_CHAINS='{"judge": ["anthropic:claude-sonnet-5"]}'.
            TaskType.JUDGE: ModelTier.STANDARD,
            # Summarizing already-generated conversation is a compression
            # task, not a generation one: LIGHT is plenty.
            TaskType.MEMORY: ModelTier.LIGHT,
            # A computational question none of the domain tool domains could
            # answer needs the strongest model available, same tier as
            # worked solutions. To get genuine extended-thinking mode (see
            # ai_gateway.thinking.thinking_kwargs) rather than just a
            # stronger plain model, point this at a direct
            # "anthropic:"/"google_genai:" model id via TASK_MODEL_CHAINS —
            # the default HEAVY chain's AnyAPI-routed entries don't qualify,
            # since thinking_kwargs dispatches on the literal provider
            # prefix, not the underlying model brand.
            TaskType.ESCALATION: ModelTier.HEAVY,
            # Layer-1 intent routing is a fast, high-throughput
            # classification task (pick one domain id), not a generation one —
            # LIGHT is plenty, matching the spec's "fast, cost-efficient"
            # router model.
            TaskType.ROUTER: ModelTier.LIGHT,
        }
    )

    # Per-task model chain overrides, take precedence over the tier
    # resolution above for a task that needs something bespoke. Configurable
    # via env, e.g. TASK_MODEL_CHAINS='{"hint": ["ollama:qwen3:4b"]}'.
    #
    # ESCALATION and ROUTER need bespoke chains rather than a shared tier, but
    # the concrete "<provider>:<model>" ids they name live in the gateway
    # (`Settings.model_chains`, keyed by `ModelChainName.ESCALATION`/`.ROUTER`
    # alongside every other chain there) so no feature-layer file references
    # a Model/Provider name — see the architecture rule "feature libraries
    # must not know model names at all". This dict just maps the owning
    # TaskType onto each; a TASK_MODEL_CHAINS env override still wins.
    task_model_chains: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.ESCALATION: get_gateway_settings().model_chains[ModelChainName.ESCALATION],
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
    # without paying for a routing round-trip. `escalation_tools_agent` is
    # bound unconditionally by `ToolRouter` on every call either way.
    # Configurable via env, e.g. TASK_TOOLS='{"chat": ["calculate"]}'.
    task_tools: dict[TaskType, list[str]] = Field(default_factory=dict)

    # Which guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run
    # on each task's input; tasks not listed get none. Configurable via
    # env, e.g.
    # TASK_GUARDRAILS='{"chat": ["pii_redactor"]}'.
    task_guardrails: dict[TaskType, list[str]] = Field(
        default_factory=lambda: {
            TaskType.CHAT: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
            TaskType.HINT: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
            TaskType.SOLUTION: [GuardrailName.PII_REDACTOR, GuardrailName.PROMPT_INJECTION_FILTER],
        }
    )

    # Input size (estimated tokens — see ai_gateway.models.estimate_tokens's
    # chars/4 heuristic, the same one the gateway itself uses to narrow a
    # chain by context window) at/above which a task's weight escalates one
    # tier (e.g. a LIGHT hint request with a huge question body runs on
    # STANDARD instead). 1000 tokens ~= the prior 4000-char threshold.
    # Configurable via env: WEIGHT_ESCALATION_TOKEN_THRESHOLD.
    weight_escalation_token_threshold: int = 1000

    # Hard budget on the main chat loop's Reason -> Act -> Observe rounds
    # (agents.flows.tutor_flow.TutorFlow.chat_reply); past
    # it, the model must answer from what it already has. Prevents runaway
    # tool loops. Configurable via env: MAX_TOOL_ROUNDS.
    max_tool_rounds: int = 3

    # Minimum cosine similarity (tools.escalation.agent, via
    # pkg.utils.cosine_similarity) between a new question's embedding and a
    # previously-escalated one, for the escalation tool domain to reuse that
    # prior answer instead of paying for another stronger-model call. Raised
    # from 0.92: at that threshold the reuse check was serving wrong answers
    # for near-paraphrases with a different meaning. Numeric operands are
    # additionally bucketed into the cache namespace (agent.py's
    # `_numeric_signature`) so this threshold only has to tell apart
    # same-number reformulations, not screen out different-number problems
    # itself. Configurable via env: ESCALATION_SIMILARITY_THRESHOLD.
    escalation_similarity_threshold: float = 0.97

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
    # `escalation_tools_agent` (see `ToolRouter`'s module docstring for the two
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
    # `escalation_tools_agent` and injects `tools.router.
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
    # pasted problem set, a huge tool result) folds sooner, and a run of
    # short chat lines can stay verbatim longer. Configurable via
    # env: RECENT_HISTORY_TOKEN_BUDGET.
    recent_history_token_budget: int = 4000

    # Plain psycopg DSN for the LangGraph checkpoint tables
    # (langgraph-checkpoint-postgres uses psycopg directly, not SQLAlchemy) —
    # separate from storages' DATABASE_URL (an SQLAlchemy "+asyncpg" DSN for
    # the ORM-backed User/ChatThreadOwner tables) even though both point at
    # the same Postgres instance by default. Defaults to the docker-compose
    # Postgres from `just up`. Configurable via env: CHECKPOINT_DATABASE_URL.
    checkpoint_database_url: str = "postgresql://ai_tutor:ai_tutor@localhost:5433/ai_tutor"

    # Origins allowed to call this API cross-origin with credentials (the
    # refresh-token cookie, the Authorization header) — the web UI is always
    # a separate origin from this backend, e.g. local/docker-compose.yml's
    # "app" profile (web on :8000, backend on :3000; see web/src/lib/config.js)
    # and dev mode (`just web-dev` on :8000, `just dev` on :3000). Configurable
    # via env, e.g. CORS_ALLOWED_ORIGINS='["https://tutor.example.com"]'.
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
def get_settings() -> TutorSettings:
    return TutorSettings()
