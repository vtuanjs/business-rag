"""Escalation tool domain: the catch-all the orchestrator delegates to when
none of the domain tools (math, physics, chemistry, ...) cover a
computational question. Unlike every other domain under `tools/`,
this one has no raw tools of its own and its whole job is one
stronger-model, thinking-mode call
(`modules.escalation.EscalationModule`), with a best-effort
semantic-reuse check in front of it and a best-effort persistence step
after it, so a developer can later turn a recurring gap into a real tool.

The semantic-reuse check/persistence is `ai_gateway.cache.SemanticCache`,
used standalone (not through `AIGateway.chat`'s own cache slot, since this
is a thinking-mode call — see that module's docstring) with a
`storages.postgres.PostgresEmbeddingCacheStore` (built via
`storages.providers.get_embedding_cache_store`) as its `EmbeddingCacheStore`
backend — its own `semantic_cache_entries` table, deliberately not the
`tool_escalations` audit trail (see `storages.postgres.models.
SemanticCacheEntry` for why merging them was wrong: a cache hit and an
audit-worthy escalation are different lifecycles).

Cosine similarity alone was serving wrong answers: two math questions that
differ only in their operands ("integrate x^2 sin x" vs "integrate x^3 sin
x") embed almost identically but have different correct answers.
`_numeric_signature` extracts every number in the query and folds it into
the cache namespace (`SemanticCache`'s `namespace` param), so a lookup can
only ever match a prior entry with the exact same numbers — embedding
similarity then only has to tell apart same-number reformulations, which
it's good at. This is on top of, not instead of,
`escalation_similarity_threshold`.

Both the namespace and the embedded text are keyed on `query` *after*
`pkg.utils.current_turn_question` strips any conversation transcript
`agents.flows.tutor_flow._escalation_query`/`_enrich_escalation_call`
prepended for reference resolution — embedding the whole enriched
transcript made every follow-up turn's cache key unique and the cache could
never hit a prior entry. The full (possibly enriched) `query` still goes to
`EscalationModule` unchanged, since it needs the transcript to resolve
references; only the cache key is turn-scoped.

Short, number-less queries ("explain", "why not?") are never cached at all
(`pkg.utils.is_meaningful_query` — shared with `ai_gateway.gateway.
AIGateway.chat`'s KV-cache gate, see that module's docstring): too little
content for embedding similarity to meaningfully match on, so caching them
either risks a hit resolving to an unrelated prior question or never
matching anything, and either way just churns the cache table with
low-value rows. A query with any digit is always cacheable regardless of
length, since `_numeric_signature` already guarantees an exact-operand
match.

This module records
*every* run (hit or miss) in the audit trail via `storages.providers.
get_escalation_store` (already allowed to import `storages`, unlike
`ai_gateway`) — plus request tracing ids read from `middlewares.
request_id`'s context vars: `storages` can't import `middlewares` itself
(`middlewares` imports `auth`, which imports `storages` — circular), so
that read has to happen here. A fresh model call's audit row id is passed
to `cache.set(..., source_ref=...)` as `SemanticCacheEntry.source_ref`, so
promoting that escalation (`tools.escalation.admin`) can invalidate
its cached answer via `storages.providers.invalidate_embedding_cache`.

`EscalationAgent` only needs an async `.run(query) -> str` method to be
wrapped by `tools.domain_agent.make_domain_tool`, which accepts any
such object.
"""

import re

from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.cache import SemanticCache, SemanticCacheMatch
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS
from modules.base import ModuleConfig
from modules.escalation import (
    DEFAULT_ESCALATION_PROMPT,
    EscalationInput,
    EscalationModule,
    EscalationOutput,
)
from settings import get_settings as get_tutor_settings
from status import StatusStage, emit_status
from task_type import TaskType
from tool_names import DomainToolName
from tools.domain_agent import make_domain_tool
from middlewares.request_id import request_id_var, thread_id_var, user_id_var
from observability.otel import observe, update_current_observation, update_current_span
from pkg.utils import current_turn_question, is_meaningful_query
from storages.postgres.models import SpanKind
from storages.providers import get_embedding_cache_store, get_escalation_store

# The escalation table's `tool_domain` label — distinct from the registry
# tool name (DomainToolName.ESCALATION, "escalation_tools_agent") since this
# identifies the *domain* of the escalation, the same field other domains'
# escalations (if any are ever added) would use.
_TOOL_DOMAIN = "escalation"

_UNSET = "-"  # middlewares.request_id.*_var's sentinel default when unset.

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _numeric_signature(query: str) -> str:
    """Cache-namespace suffix so `SemanticCache` can never bridge two
    questions with different operands, no matter how close their embeddings
    are — see the module docstring."""
    numbers = _NUMBER_RE.findall(query)
    return ",".join(numbers) if numbers else "_none_"


def _optional_str(value: str) -> str | None:
    return None if value == _UNSET else value


def _optional_user_id(value: str) -> int | None:
    if value == _UNSET:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _format_answer(steps: list[str], final_answer: str, *, reused_from: str | None = None) -> str:
    # Double newlines, not single — markdown collapses a single "\n" into a
    # space, which ran every "Step N:" together as one unreadable paragraph
    # instead of one line per step.
    numbered = "\n\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(steps))
    answer = f"{numbered}\n\nFinal answer: {final_answer}"
    if reused_from:
        # Told to the model, not just logged: it's what decides whether the
        # reused answer actually fits this turn's (possibly rephrased)
        # question, and it can only do that if it knows which prior
        # question the answer was cached for.
        answer = f'(Reused from a similar earlier question: "{reused_from}")\n\n{answer}'
    return answer


class EscalationAgent:
    """Runs `query` through the escalation flow: best-effort semantic reuse
    check, then (on a miss) the escalation module, then best-effort
    persistence. Never raises — a `GatewayError` or a storage failure both
    degrade to a structured error string or a skipped side-effect."""

    def __init__(self, gateway: AIGateway | None = None):
        self.gateway = gateway or get_gateway()

    @observe(name="escalation_run", kind=SpanKind.ESCALATION)
    async def run(self, query: str) -> str:
        settings = get_tutor_settings()
        model_chain = settings.model_chain_for(TaskType.ESCALATION, input_chars=len(query))
        turn_question = current_turn_question(query)
        cacheable = is_meaningful_query(turn_question)
        cache = SemanticCache(
            backend=get_embedding_cache_store(), threshold=settings.escalation_similarity_threshold
        )
        namespace = f"{EscalationOutput.__name__}:{_numeric_signature(turn_question)}"

        cached = (
            await cache.get(
                turn_question,
                model_chain=model_chain or [],
                temperature=0.0,
                schema=EscalationOutput,
                namespace=namespace,
            )
            if cacheable
            else None
        )
        if cached is not None:
            return await self._semantic_cache_hit(query, cached, cache.last_match)

        emit_status(StatusStage.ESCALATING)
        module = EscalationModule(
            ModuleConfig(
                model_chain=model_chain,
                system_prompt=DEFAULT_ESCALATION_PROMPT,
                temperature=0.0,
                thinking=True,
            ),
            gateway=self.gateway,
        )
        try:
            emit_status(StatusStage.THINKING)
            output = await module.run(EscalationInput(question=query))
        except GatewayError as exc:
            return f"Error: escalation tool domain is unavailable: {exc}"

        escalation_id = await self._record_escalation(query, model_chain, output)
        if cacheable:
            await cache.set(
                turn_question,
                output,
                model_chain=model_chain or [],
                temperature=0.0,
                schema=EscalationOutput,
                namespace=namespace,
                source_ref=escalation_id,
                question=turn_question,
            )
        return _format_answer(output.steps, output.final_answer)

    @observe(name="semantic_cache_hit", kind=SpanKind.SEMANTIC_CACHE_HIT)
    async def _semantic_cache_hit(
        self, query: str, cached: EscalationOutput, match: SemanticCacheMatch | None
    ) -> str:
        """Wraps only the actual-hit path in its own span — unlike
        `ai_gateway.tracing.OtelTracer.on_cache_hit` (which fires
        unconditionally from a dedicated hook), `SemanticCache.get` is called
        every time and returns `None` on a miss, so gating this on `cached is
        not None` keeps a `SEMANTIC_CACHE_HIT` span meaning what its name
        says: an actual reuse, not a lookup attempt. Stamps the query/answer
        plus the matched entry's id/similarity/source_ref onto the span so a
        hit is inspectable from `/admin`'s session view, not just a
        `SEMANTIC_CACHE_HIT`-kind span with no attributes."""
        reused_from = match.question if match else None
        answer = _format_answer(cached.steps, cached.final_answer, reused_from=reused_from)
        update_current_observation(input=query, output=answer)
        metadata = (
            {"matched_entry_id": match.entry_id, "similarity": match.similarity} if match else {}
        )
        if match and match.source_ref:
            metadata["source_ref"] = match.source_ref
        update_current_span(metadata=metadata)
        return answer

    async def _record_escalation(
        self, query: str, model_chain: list[str] | None, output: EscalationOutput
    ) -> str | None:
        """Best-effort write to the `tool_escalations` audit trail — a
        failure here must never block the reply, same philosophy as the
        cache lookup/save. Returns the new row's id (used as `SemanticCache
        Entry.source_ref`, so promoting this escalation can invalidate its
        cached answer) or `None` on failure."""
        try:
            async with get_escalation_store() as store:
                row = await store.save(
                    tool_domain=_TOOL_DOMAIN,
                    question=query,
                    model_chain=model_chain or [],
                    thinking_budget_tokens=DEFAULT_THINKING_BUDGET_TOKENS,
                    reply_schema=EscalationOutput.__name__,
                    reply_payload=output.model_dump(mode="json"),
                    thread_id=_optional_str(thread_id_var.get()),
                    user_id=_optional_user_id(user_id_var.get()),
                    request_id=_optional_str(request_id_var.get()),
                )
            return row.id
        except Exception:  # noqa: BLE001 — best-effort audit trail, never blocks the reply
            return None


_AGENT = EscalationAgent()

escalation_tools_agent = make_domain_tool(
    DomainToolName.ESCALATION,
    "Delegate a computational question to the escalation tool domain when "
    "none of the other tool domains (math, text, measurement, quant, "
    "datetime, physics, chemistry) cover it. Uses a stronger model in "
    "extended-thinking mode to work the problem out step by step — use "
    "this instead of guessing or computing an uncovered case yourself. "
    'Example: escalation_tools_agent("integrate x^2 * sin(x) dx") -> '
    '"Step 1: ...\\nStep 2: ...\\nFinal answer: ...".',
    _AGENT,
)
