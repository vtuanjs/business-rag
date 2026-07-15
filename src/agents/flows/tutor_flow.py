"""Multi-step LLM orchestration for the tutor, kept out of graph.py so the
graph stays about routing, not business logic."""

import json
import logging

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from agents.context import TutorContext
from agents.memory import condense_history
from examples.retriever import ExampleRetriever, format_examples
from observability.otel import (
    observe,
    score_current_trace,
    update_current_observation,
    update_current_span,
)
from agents.state import TutorState
from status import StatusStage, emit_status, emit_token
from ai_gateway import AIGateway, GatewayError, get_gateway
from ai_gateway.guardrails import resolve_guardrails
from pkg.utils import ESCALATION_CURRENT_QUESTION_MARKER, short_hash, uuid7
from modules.base import ModuleConfig
from modules.hint import HintInput, HintModule, HintOutput
from modules.solution import SolutionInput, SolutionModule, SolutionOutput
from settings import get_settings as get_tutor_settings
from tool_names import DomainToolName, ToolDomain
from tools import DOMAIN_TOOLS, TOOL_REGISTRY, resolve_tools
from tools.router import ToolRouter, ToolSelection
from storages.interface import ExampleOutputField
from storages.postgres.models import SpanKind

logger = logging.getLogger(__name__)

# Fixed refusal for guardrail-blocked input — a constant so evals and tests
# can detect the block deterministically instead of pattern-matching prose.
GUARDRAIL_REFUSAL = "I can't help with that request. Let's get back to the material."

# `AIMessage.additional_kwargs` key set whenever `escalation_tools_agent` (a
# fallback reasoning model, not a verified calculator tool) contributed to
# the turn's reply. Carried through LangGraph's checkpointed message state
# and surfaced to the client (`api.schemas.ChatMessage.need_verified`) so the
# UI can flag the answer instead of baking a disclaimer into the reply text.
NEED_VERIFIED_KEY = "need_verified"

# When the router confidently matched a compute domain, force the round-0
# model call to actually call a tool instead of answering directly. This
# defends against weak fallback models (e.g. the free last-resort chain link
# reached once every paid provider is over budget) that ignore the "tool use
# is mandatory" system prompt and compute the answer from their own
# unreliable arithmetic. LangChain normalizes "required" per provider.
_FORCE_TOOL_CHOICE = "required"

# Score emitted on every confident compute-domain match: 1.0 when
# the model called a tool on its own, 0.0 when we had to force escalation.
# Averaged across traces this is the tool-compliance rate — the exact metric
# the deterministic escalation fallback exists to defend, tracked for free
# (deterministic, no judge model). Comment is capped so a long question
# doesn't bloat the score payload.
_TOOL_COMPLIANCE_SCORE = "tool_compliance"
_SCORE_COMMENT_MAX_CHARS = 200
# A short hash of the resolved system prompt actually used this call — tags
# the trace with which prompt edit was live, so a live quality regression can
# be pinned to a specific prompt version instead of just "sometime between
# these two deploys." Categorical (not numeric): it's an identifier, not a
# quantity to average.
_PROMPT_VERSION_SCORE = "prompt_version"

# Emitted whenever the tool loop replays a cached result instead of
# re-executing an identical (name+args) call — a stuck-loop signal that
# would otherwise be invisible on the trace (the model still gets a normal
# tool result, just not a freshly computed one). Value is the repeated
# tool's name, so a dashboard can slice which tool loops most often.
_TOOL_LOOP_DETECTED_SCORE = "tool_loop_detected"

# Domain tools (e.g. "math_tools_agent") delegate to a sub-agent; every other
# granted tool executes directly. Distinguishes "delegating" from
# "calling_tool" status events without guessing from the tool name.
_DOMAIN_TOOL_NAMES = frozenset(tool.name for tool in DOMAIN_TOOLS)


def _tool_call_signature(call: dict) -> tuple[str, str]:
    return call["name"], json.dumps(call.get("args", {}), sort_keys=True, default=str)


class TutorFlow:
    def __init__(self, state: TutorState, context: TutorContext, gateway: AIGateway | None = None):
        self.state = state
        self.context = context
        self.gateway = gateway or get_gateway()
        # 2-layer tool routing: narrows a task's granted domain tools to the
        # relevant raw tools per query (see tools.router). Shares
        # this flow's gateway so its Layer-1 router call rides the same
        # fallback chain (and the same stub in tests).
        self.tool_router = ToolRouter(gateway=self.gateway)
        # Dynamic few-shot example retrieval for hint/solution (see
        # examples) — on top of the static examples already baked
        # into their prompts.
        self.example_retriever = ExampleRetriever()

    @observe(name="generate_hints", kind=SpanKind.HINT)
    async def generate_hints(self, *, config: dict | None = None) -> HintOutput:
        score_current_trace(
            name=_PROMPT_VERSION_SCORE,
            value=short_hash(self.context.hint_system_prompt),
            data_type="CATEGORICAL",
        )
        question = self.state.question or ""
        blocked, (question, student_attempt) = await self._apply_text_guardrails(
            [question, self.state.student_attempt], self.context.hint_guardrail_names
        )
        if blocked:
            update_current_observation(input=question, output=GUARDRAIL_REFUSAL)
            return HintOutput(hints=[GUARDRAIL_REFUSAL])
        tool_context, tool_domain = await self._gather_tool_context(
            question=question or "",
            extra_context=student_attempt,
            image_url=self.state.question_image_url,
            tool_names=self.context.hint_tool_names,
            model_chain=self.context.hint_model_chain,
            temperature=self.context.hint_temperature,
            max_tokens=self.context.hint_max_tokens,
            config=config,
        )
        examples = await self.example_retriever.retrieve(
            output_field=ExampleOutputField.HINT,
            question=question or "",
            domain=tool_domain,
            grade=self.context.grade,
            school=self.context.school.value if self.context.school else None,
        )
        module = HintModule(
            ModuleConfig(
                model_chain=self.context.hint_model_chain,
                temperature=self.context.hint_temperature,
                system_prompt=self.context.hint_system_prompt,
                max_tokens=self.context.hint_max_tokens,
            ),
            gateway=self.gateway,
        )
        result = await module.run(
            HintInput(
                question=question or "",
                student_attempt=student_attempt,
                image_url=self.state.question_image_url,
                tool_context=tool_context,
                few_shot_examples=format_examples(ExampleOutputField.HINT, examples),
                student_level=self.context.student_level_description(),
            ),
            config=config,
        )
        update_current_observation(input=question, output="\n".join(result.hints))
        return result

    @observe(name="generate_solution", kind=SpanKind.SOLUTION)
    async def generate_solution(self, *, config: dict | None = None) -> SolutionOutput:
        score_current_trace(
            name=_PROMPT_VERSION_SCORE,
            value=short_hash(self.context.solution_system_prompt),
            data_type="CATEGORICAL",
        )
        question = self.state.question or ""
        blocked, (question,) = await self._apply_text_guardrails(
            [question], self.context.solution_guardrail_names
        )
        if blocked:
            update_current_observation(input=question, output=GUARDRAIL_REFUSAL)
            return SolutionOutput(overview=GUARDRAIL_REFUSAL, steps=[], final_answer="")
        question = question or ""
        tool_context, tool_domain = await self._gather_tool_context(
            question=question,
            extra_context=None,
            image_url=self.state.question_image_url,
            tool_names=self.context.solution_tool_names,
            model_chain=self.context.solution_model_chain,
            temperature=self.context.solution_temperature,
            max_tokens=self.context.solution_max_tokens,
            config=config,
        )
        examples = await self.example_retriever.retrieve(
            output_field=ExampleOutputField.SOLUTION,
            question=question,
            domain=tool_domain,
            grade=self.context.grade,
            school=self.context.school.value if self.context.school else None,
        )
        module = SolutionModule(
            ModuleConfig(
                model_chain=self.context.solution_model_chain,
                temperature=self.context.solution_temperature,
                system_prompt=self.context.solution_system_prompt,
                max_tokens=self.context.solution_max_tokens,
                thinking=self.context.solution_thinking,
                thinking_budget_tokens=self.context.solution_thinking_budget_tokens,
            ),
            gateway=self.gateway,
        )
        result = await module.run(
            SolutionInput(
                question=question,
                image_url=self.state.question_image_url,
                tool_context=tool_context,
                few_shot_examples=format_examples(ExampleOutputField.SOLUTION, examples),
                student_level=self.context.student_level_description(),
            ),
            config=config,
        )
        update_current_observation(input=question, output=result.final_answer)
        return result

    @observe(name="chat_reply", kind=SpanKind.CHAT)
    async def chat_reply(self, *, config: dict | None = None) -> list[BaseMessage]:
        """One conversational turn over the accumulated message history.

        Runs a bounded tool loop (Reason -> Act -> Observe) when the context
        grants tools: the model may request registered tools, we execute
        them and feed results back until it produces a final answer or the
        round budget runs out. Returns every message produced this turn
        (tool-call requests, tool results, final reply) so the graph can
        persist the full trajectory on the thread.
        """
        score_current_trace(
            name=_PROMPT_VERSION_SCORE,
            value=short_hash(self.context.chat_system_prompt),
            data_type="CATEGORICAL",
        )
        history = list(self.state.messages)
        # "routing" (ORCHESTRATING) covers the guardrail preamble here. The two
        # real, potentially-slow async steps that follow each emit their own
        # status: memory summarizing (condense_history -> SUMMARIZING, long
        # threads only) and tool selection (_resolve_chat_tools ->
        # SELECTING_TOOLS). The lifecycle the UI shows is roughly:
        # routing -> [summarizing] -> selecting_tools -> routing (reasoning)
        # -> delegating/calling_tool -> answering.
        emit_status(StatusStage.ORCHESTRATING)
        blocked = await self._apply_input_guardrails(history)
        if blocked is not None:
            update_current_observation(
                input=self._latest_user_text(history), output=self._content_text(blocked.content)
            )
            return [blocked]

        # Rolling-summary memory: condense old turns so long threads stop
        # growing the prompt linearly. Only the tail not yet folded into
        # chat_summary is considered — otherwise every turn past
        # keep_recent_turns would re-condense turns a prior call already
        # summarized. Persisted back onto self.state so the caller
        # (graph.py's chat node) can checkpoint it for next turn.
        unfolded = history[self.state.condensed_message_count :]
        summary, recent = await condense_history(
            unfolded,
            existing_summary=self.state.chat_summary,
            gateway=self.gateway,
            model_chain=self.context.memory_model_chain,
            temperature=self.context.memory_temperature,
            system_prompt=self.context.memory_system_prompt,
            max_tokens=self.context.memory_max_tokens,
            config=config,
        )
        self.state.chat_summary = summary
        self.state.condensed_message_count = len(history) - len(recent)

        query = self._latest_user_text(history)
        selection = await self._resolve_chat_tools(history)
        update_current_span(
            metadata={
                "tool_domain_matched": selection.domain_matched,
                "tool_domain": selection.domain.value if selection.domain else None,
            }
        )
        tools = selection.tools
        tools_by_name = {tool.name: tool for tool in tools}
        messages: list = [SystemMessage(content=self.context.chat_system_prompt)]
        student_level = self.context.student_level_description()
        if student_level:
            messages.append(
                SystemMessage(
                    content=(
                        f"Student level: {student_level}. Use only methods appropriate for "
                        "this level (e.g. don't reach for a technique not yet taught at "
                        "this grade)."
                    )
                )
            )
        if selection.notice:
            messages.append(SystemMessage(content=selection.notice))
        # Same few-shot grounding hint/solution already get (examples),
        # reused here so a self-composed explanation (rule 5: a "why"-style
        # follow-up on an already-established result, answered without a new
        # tool/escalation call) follows the bank's overview/steps/final-answer
        # structure instead of free-form prose. Only on a confident
        # compute-domain match — most chat turns aren't worked-example shaped,
        # and retrieval is an extra embedding call per turn. Best-effort like
        # every other example-bank lookup: a miss just omits the block.
        if selection.domain_matched and query:
            examples = await self.example_retriever.retrieve(
                output_field=ExampleOutputField.SOLUTION,
                question=query,
                domain=selection.domain,
                grade=self.context.grade,
                school=self.context.school.value if self.context.school else None,
            )
            examples_block = format_examples(ExampleOutputField.SOLUTION, examples)
            if examples_block:
                messages.append(
                    SystemMessage(
                        content=(
                            "If you explain a step-by-step derivation yourself "
                            "(not a verbatim tool/escalation quote), structure it "
                            "like these worked examples — short overview, numbered "
                            "steps, final answer — instead of free-form prose:\n\n" + examples_block
                        )
                    )
                )
        if summary:
            messages.append(SystemMessage(content=f"Conversation so far (summary):\n{summary}"))
        messages.extend(recent)
        self._attach_image_for_this_call(messages)
        produced: list[BaseMessage] = []
        # Maps a tool call's (name, args) signature to the content it already
        # produced this turn — a repeat of the same call replays that cached
        # result instead of re-executing (e.g. re-paying escalation's cost),
        # since it's a stuck loop, not new information.
        seen_calls: dict[tuple[str, str], str] = {}

        # Tool selection (and any summarizing) is done; the round-0 model
        # call — where the model reasons about the request and decides which
        # tools to call — is the next slow step. Re-assert "routing" so the UI
        # doesn't linger on "selecting_tools" through it (it flips to
        # delegating/calling_tool or answering as soon as that call returns).
        emit_status(StatusStage.ORCHESTRATING)
        max_tool_rounds = get_tutor_settings().max_tool_rounds
        for round_num in range(max_tool_rounds if tools else 0):
            logger.debug(
                "tool-loop round %d: model_chain=%s", round_num, self.context.chat_model_chain
            )
            # Rounds after 0 are reached only after a tool ran, and the model's
            # usual next move is to compose its reply from the result — and
            # THAT generation is the slow part (tool execution itself is fast).
            # Emit "answering" BEFORE this call so it's visible during that
            # latency, not emitted after the reply already exists (which would
            # flash for ~0ms right before tokens stream and look missing, while
            # the stale "calling_tool" lingered through the slow part). If the
            # model instead requests another tool, the status flips to
            # delegating/calling_tool just below.
            if round_num > 0:
                emit_status(StatusStage.ANSWERING)
            # Only force on round 0: after a tool has run, the model must be
            # free to compose its reply from the result — forcing again would
            # loop it into calling tools until the round budget runs out.
            force_tool = selection.domain_matched and round_num == 0
            # Round 0 always buffers: `force_tool`'s nudge can still fail
            # (Ollama ignores tool_choice) and trigger `_force_escalation`
            # below, which discards this call's reply entirely — streaming it
            # first would show the client text that then vanishes. Rounds
            # after an escalation call also buffer, so
            # `_repair_if_escalation_dropped` can still swap a paraphrased
            # reply for the tool's verbatim text before anything is shown.
            # Every other round after 0 — a domain tool ran and the model is
            # composing its answer from the result — streams for real TTFT.
            escalation_ran = any(
                isinstance(message, ToolMessage) and message.name == DomainToolName.ESCALATION
                for message in produced
            )
            try:
                if round_num > 0 and not escalation_ran:
                    reply = await self._stream_round(messages, tools, config=config)
                else:
                    reply = await self.gateway.chat(
                        messages,
                        model_chain=self.context.chat_model_chain,
                        temperature=self.context.chat_temperature,
                        tools=tools,
                        tool_choice=_FORCE_TOOL_CHOICE if force_tool else None,
                        max_tokens=self.context.chat_max_tokens,
                        config=config,
                    )
            except GatewayError:
                # No tool-capable model available (e.g. keyless local dev on
                # a tiny Ollama model) — degrade to plain chat.
                logger.warning("No tool-capable model in chain; answering without tools")
                break
            requested_calls = getattr(reply, "tool_calls", None)
            if round_num == 0 and selection.domain_matched:
                # Deterministic, judge-free quality signal: on a confident
                # compute-domain match, did the model call a tool itself
                # (1.0) or did we have to force escalation (0.0)? The
                # average across sessions is the tool-compliance rate this
                # fallback exists to protect — measured for free, no model
                # cost.
                score_current_trace(
                    name=_TOOL_COMPLIANCE_SCORE,
                    value=1.0 if requested_calls else 0.0,
                    data_type="NUMERIC",
                    comment=query[:_SCORE_COMMENT_MAX_CHARS],
                )
            if not requested_calls:
                logger.debug("tool-loop round %d: final answer, no tool calls requested", round_num)
                # Deterministic escalation fallback: the router confidently
                # placed this query in a compute domain, yet the model
                # answered without calling any tool — i.e. it computed from
                # its own (unreliable) knowledge. `tool_choice` can't prevent
                # this on providers that ignore it (Ollama does), so enforce
                # it in code: on round 0 only, call escalation ourselves and
                # relay its verbatim derivation instead of trusting the
                # model's direct answer. Model-independent, unlike the prompt
                # and `tool_choice` nudges.
                if round_num == 0 and selection.domain_matched:
                    escalation_query = self._escalation_query(query, summary, recent)
                    forced = await self._force_escalation(
                        escalation_query, tools_by_name, domain=selection.domain
                    )
                    if forced is not None:
                        request, observation = forced
                        final = AIMessage(content=str(observation.content))
                        final.additional_kwargs[NEED_VERIFIED_KEY] = True
                        update_current_observation(
                            input=query, output=self._content_text(final.content)
                        )
                        return [request, observation, final]
                final = self._repair_if_escalation_dropped(produced, reply)
                update_current_observation(input=query, output=self._content_text(final.content))
                return [*produced, final]

            logger.info(
                "tool-loop round %d: tool calls requested=%s",
                round_num,
                [call["name"] for call in requested_calls],
            )
            messages.append(reply)
            produced.append(reply)
            for call in reply.tool_calls:
                call = self._enrich_escalation_call(call, summary, recent)
                signature = _tool_call_signature(call)
                if signature in seen_calls:
                    logger.warning(
                        "tool-loop round %d: repeated call detected, replaying cached "
                        "result instead of re-executing: %s",
                        round_num,
                        signature,
                    )
                    score_current_trace(
                        name=_TOOL_LOOP_DETECTED_SCORE,
                        value=call["name"],
                        data_type="CATEGORICAL",
                    )
                    observation = ToolMessage(
                        content=seen_calls[signature], tool_call_id=call["id"], name=call["name"]
                    )
                else:
                    observation = await self._run_tool_call(
                        call, tools_by_name, domain=selection.domain
                    )
                    seen_calls[signature] = observation.content
                logger.info(
                    "tool-loop round %d: tool %s result=%r",
                    round_num,
                    observation.name,
                    observation.content,
                )
                messages.append(observation)
                produced.append(observation)

        # Round budget exhausted (or no tools granted): final answer, no tools.
        logger.debug(
            "tool-loop: round budget exhausted or no tools; final answer without tools, "
            "model_chain=%s",
            self.context.chat_model_chain,
        )
        emit_status(StatusStage.ANSWERING)
        escalation_ran = any(
            isinstance(message, ToolMessage) and message.name == DomainToolName.ESCALATION
            for message in produced
        )
        if escalation_ran:
            # `_repair_if_escalation_dropped` below might still swap this
            # reply out for the tool's raw text — buffer the full response
            # rather than streaming tokens the client could see replaced a
            # moment later.
            try:
                reply = await self.gateway.chat(
                    messages,
                    model_chain=self.context.chat_model_chain,
                    temperature=self.context.chat_temperature,
                    max_tokens=self.context.chat_max_tokens,
                    config=config,
                )
            except GatewayError:
                logger.warning("Final post-tool-loop gateway call failed; no model available")
                raise
        else:
            # No escalation ran this turn (whether or not a different domain
            # tool did, or none ran at all), so `_repair_if_escalation_dropped`
            # is a no-op below — safe to stream real tokens to the client via
            # emit_token instead of generating the full text first and
            # chunking it after (see api/service.py's stream_chat_events).
            chunks: list[str] = []
            try:
                async for chunk in self.gateway.stream(
                    messages,
                    model_chain=self.context.chat_model_chain,
                    temperature=self.context.chat_temperature,
                    max_tokens=self.context.chat_max_tokens,
                    config=config,
                ):
                    if chunk.text:
                        chunks.append(chunk.text)
                        emit_token(chunk.text)
            except GatewayError:
                logger.warning("Final post-tool-loop gateway call failed; no model available")
                raise
            reply = AIMessage(content="".join(chunks))
        final = self._repair_if_escalation_dropped(produced, reply)
        update_current_observation(input=query, output=self._content_text(final.content))
        return [*produced, final]

    async def _stream_round(
        self,
        messages: list,
        tools: list[BaseTool],
        *,
        config: dict | None,
    ) -> AIMessage:
        """Stream a tool-loop round's model call, relaying text live via
        `emit_token`, and reconstruct the accumulated tool-call requests (if
        any) from the trailing `StreamChunk` `AIGateway.stream(tools=...)`
        yields once the provider stream ends (see `StreamChunk`'s docstring).
        Returned as a plain `AIMessage` so callers can treat it exactly like
        a buffered `gateway.chat(tools=...)` result."""
        chunks: list[str] = []
        tool_calls: list[dict] = []
        async for chunk in self.gateway.stream(
            messages,
            model_chain=self.context.chat_model_chain,
            temperature=self.context.chat_temperature,
            tools=tools,
            tool_choice=None,
            max_tokens=self.context.chat_max_tokens,
            config=config,
        ):
            if chunk.text:
                chunks.append(chunk.text)
                emit_token(chunk.text)
            if chunk.tool_calls is not None:
                tool_calls = chunk.tool_calls
        return AIMessage(content="".join(chunks), tool_calls=tool_calls)

    async def _force_escalation(
        self, query: str, tools_by_name: dict[str, BaseTool], *, domain: ToolDomain | None = None
    ) -> tuple[AIMessage, ToolMessage] | None:
        """Invoke `escalation_tools_agent` ourselves — without asking the
        model — and return the synthetic tool-call request plus its
        observation, so the turn's persisted trajectory still reads as a
        normal tool round. Returns None if escalation isn't bound (it always
        is in practice) or the query is empty (nothing to escalate)."""
        escalation = tools_by_name.get(DomainToolName.ESCALATION)
        if escalation is None or not query:
            return None
        call = {"name": DomainToolName.ESCALATION.value, "args": {"query": query}, "id": uuid7()}
        logger.info("tool-loop: model skipped tools on a matched domain; forcing escalation")
        observation = await self._run_tool_call(call, tools_by_name, domain=domain)
        request = AIMessage(content="", tool_calls=[call])
        return request, observation

    def _repair_if_escalation_dropped(
        self, produced: list[BaseMessage], reply: AIMessage
    ) -> AIMessage:
        """`escalation_tools_agent` results are already correct and
        correctly formatted (see `tools.escalation.agent`) — but the
        model composing the final reply sometimes paraphrases or reformats
        them anyway despite `chat_system_prompt` instructing it to relay them
        verbatim. Retrying with a stronger model wouldn't guarantee
        compliance either, so this is a free, deterministic check instead: if
        this turn's escalation result text didn't survive verbatim into the
        reply, substitute the tool's raw, already-correct text rather than
        the model's rewrite. Either way, the reply is flagged
        `NEED_VERIFIED_KEY` — it came (in full or in part) from a fallback
        reasoning model, not a verified calculator tool.

        Only the verbatim-substitution applies when escalation was the
        *sole* tool this turn — if a domain tool also ran (e.g. a multi-part
        question needing both `kinetic_energy` and escalation), the
        escalation result is only part of the answer, so blanket-replacing
        the reply would silently drop the other tool's contribution. Trust
        the model's composed reply in that case instead (still flagged)."""
        escalation_result = next(
            (
                message.content
                for message in reversed(produced)
                if isinstance(message, ToolMessage) and message.name == DomainToolName.ESCALATION
            ),
            None,
        )
        if escalation_result is None:
            return reply
        other_tool_ran = any(
            isinstance(message, ToolMessage) and message.name != DomainToolName.ESCALATION
            for message in produced
        )
        final = reply
        if not other_tool_ran and not (
            isinstance(reply.content, str) and str(escalation_result) in reply.content
        ):
            final = AIMessage(content=str(escalation_result))
        final.additional_kwargs[NEED_VERIFIED_KEY] = True
        return final

    async def _resolve_chat_tools(self, history: list) -> ToolSelection:
        """Pick this turn's tools via 2-layer routing over the latest user
        message (see `ToolRouter.select_tools`)."""
        query = self._latest_user_text(history)
        if not query:
            # Can't embed nothing to route on — resolve any raw-tool-name
            # override as-is, still with escalation always available.
            escalation = TOOL_REGISTRY[DomainToolName.ESCALATION]
            return ToolSelection(tools=[*resolve_tools(self.context.chat_tool_names), escalation])
        return await self.tool_router.select_tools(
            query=query, raw_tool_names=self.context.chat_tool_names
        )

    @staticmethod
    def _content_text(content: object) -> str:
        """Plain text of a message's content, dropping non-text parts of the
        multimodal content-list shape (text + image blocks)."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""

    @classmethod
    def _latest_user_text(cls, messages: list) -> str:
        """The newest human turn's text — the routing query."""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return cls._content_text(message.content)
        return ""

    def _escalation_query(
        self, question: str, summary: str | None, recent: list[BaseMessage]
    ) -> str:
        """Escalation answers a single self-contained question, but a
        follow-up turn ("now solve it for m=2") only resolves against the
        earlier turns. When prior context exists (a rolling summary or
        earlier turns), prepend a compact transcript so the escalation model
        can resolve references; otherwise return the question unchanged — the
        common first-turn case stays byte-identical, which also keeps
        escalation's semantic-cache key (the query itself) clean."""
        context: list[str] = []
        if summary:
            context.append(f"Summary of earlier conversation: {summary}")
        for message in recent:
            text = self._content_text(message.content)
            if not text or text == question:
                continue
            if isinstance(message, HumanMessage):
                context.append(f"Student: {text}")
            elif isinstance(message, AIMessage):
                context.append(f"Tutor: {text}")
        if not context:
            return question
        transcript = "\n".join(context)
        return f"{transcript}\n\n{ESCALATION_CURRENT_QUESTION_MARKER}{question}"

    def _enrich_escalation_call(
        self, call: dict, summary: str | None, recent: list[BaseMessage]
    ) -> dict:
        """Apply `_escalation_query`'s context-prepending to a
        model-initiated `escalation_tools_agent` call, not just the
        `_force_escalation` fallback's own. Escalation's semantic-cache
        namespace is derived from its `query` argument alone
        (`tools.escalation.agent._numeric_signature`); a referential
        follow-up like "explain" carries no operands of its own, so a
        compliant model calling the tool directly with that raw text — no
        enrichment applied — collides in the cache with any other
        no-digits follow-up from a different question/thread, and (cache
        aside) leaves `EscalationModule` with no idea what "explain" refers
        to even on a miss. Non-escalation calls pass through unchanged."""
        if call["name"] != DomainToolName.ESCALATION.value:
            return call
        query = call["args"].get("query", "")
        enriched = self._escalation_query(query, summary, recent)
        if enriched == query:
            return call
        return {**call, "args": {**call["args"], "query": enriched}}

    def _attach_image_for_this_call(self, messages: list) -> None:
        """Swap the newest human turn's content for a multimodal list
        (text + `context.chat_image_block`) — for this gateway call only.
        `messages` is a fresh list built by `chat_reply` from `self.state`'s
        objects by reference, so replacing an element here never mutates
        `self.state.messages` (what the checkpointer persists)."""
        if not self.context.chat_image_block:
            return
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], HumanMessage):
                text = messages[i].content
                messages[i] = HumanMessage(
                    content=[{"type": "text", "text": text}, self.context.chat_image_block]
                )
                return

    async def _run_tool_call(
        self,
        call: dict,
        tools_by_name: dict[str, BaseTool],
        *,
        domain: ToolDomain | None = None,
    ) -> ToolMessage:
        """Emit the right status for one requested tool call (delegating for a
        domain tool, calling_tool otherwise), execute it, and return the
        observation — shared by `chat_reply`'s loop and the hint/solution
        tool-context pre-round, which then do their own bookkeeping. `domain`
        is the router's matched `ToolDomain` (`ToolSelection.domain`), stamped
        onto the tool-call span so a trace shows which domain routing
        resolved to, not just which tool ran."""
        name = call["name"]
        if name in _DOMAIN_TOOL_NAMES:
            emit_status(StatusStage.DELEGATING, agent=name)
        else:
            emit_status(StatusStage.CALLING_TOOL, tool=name)
        content = await self._execute_tool(tools_by_name, name, call["args"], domain=domain)
        return ToolMessage(content=content, tool_call_id=call["id"], name=name)

    @observe(name="tool_call", kind=SpanKind.TOOL)
    async def _execute_tool(
        self,
        tools_by_name: dict[str, BaseTool],
        name: str,
        args: dict,
        *,
        domain: ToolDomain | None = None,
    ) -> str:
        # Span starts named "tool_call" (the `@observe` default, since the
        # tool name isn't known until the call arrives) — rename + tag it
        # here so the trace waterfall shows which tool actually ran and which
        # domain the 2-layer router matched it under.
        update_current_span(
            name=f"tool_call:{name}",
            metadata={"tool_name": name, "tool_domain": domain.value if domain else None},
        )
        tool = tools_by_name.get(name)
        if tool is None:
            result = f"Error: unknown tool {name!r}."
            update_current_observation(input=args, output=result)
            return result
        try:
            result = str(await tool.ainvoke(args))
            update_current_observation(input=args, output=result)
            return result
        except Exception as exc:  # noqa: BLE001 — surfaced to the model
            result = f"Error: tool {name!r} failed: {exc}"
            update_current_observation(input=args, output=result)
            return result

    async def _apply_input_guardrails(self, history: list) -> AIMessage | None:
        """Run configured guardrails over the latest user message, rewriting
        it in place (e.g. PII placeholders). Returns a refusal message when
        a guardrail blocks — the model is never called in that case."""
        guardrails = resolve_guardrails(self.context.chat_guardrail_names)
        if not guardrails or not history:
            return None
        content = getattr(history[-1], "content", None)
        if not isinstance(content, str):
            return None
        for guardrail in guardrails:
            verdict = await guardrail.check(content)
            if not verdict.allowed:
                logger.warning("Guardrail %s blocked input: %s", guardrail.name, verdict.reason)
                return AIMessage(content=GUARDRAIL_REFUSAL)
            content = verdict.text
        if content != history[-1].content:
            history[-1] = HumanMessage(content=content)
        return None

    async def _apply_text_guardrails(
        self, texts: list[str | None], guardrail_names: list[str]
    ) -> tuple[bool, list[str | None]]:
        """Same policy pipeline as `_apply_input_guardrails`, for hint/solution:
        a question (plus an optional student attempt) rather than a message
        history. Unlike chat there's no `state.messages` to rewrite in place,
        so callers must use the returned texts (e.g. PII placeholders) for
        the actual module call and tool-context gathering — passing the raw
        `texts` through instead would leak PII to the provider and, since
        OTel tracing wraps these flow methods (`observe`), to the trace
        too."""
        guardrails = resolve_guardrails(guardrail_names)
        if not guardrails:
            return False, texts
        rewritten = list(texts)
        for i, text in enumerate(texts):
            if not text:
                continue
            for guardrail in guardrails:
                verdict = await guardrail.check(text)
                if not verdict.allowed:
                    logger.warning("Guardrail %s blocked input: %s", guardrail.name, verdict.reason)
                    return True, texts
                text = verdict.text
            rewritten[i] = text
        return False, rewritten

    async def _gather_tool_context(
        self,
        *,
        question: str,
        extra_context: str | None,
        image_url: str | None,
        tool_names: list[str],
        model_chain: list[str] | None,
        temperature: float,
        max_tokens: int | None,
        config: dict | None,
    ) -> tuple[str | None, ToolDomain | None]:
        """Run a small bounded tool round ahead of a single-shot
        structured-output call (HintModule/SolutionModule), so a hint or
        worked solution can rely on an exact computed value instead of the
        model doing arithmetic itself. Unlike `chat_reply`'s multi-turn
        Reason->Act->Observe loop over conversation history, this always
        starts from a fresh one-off exchange (there's no history to loop
        over) but still allows up to `max_tool_rounds` rounds, since a
        question can need more than one tool call (e.g. compute, then
        convert units). Returns (concatenated tool results as plain text, or
        None if none were called; the matched `ToolDomain`, or None) — the
        domain is threaded back so the caller can scope its own example-bank
        retrieval to it."""
        selection = await self.tool_router.select_tools(query=question, raw_tool_names=tool_names)
        update_current_span(
            metadata={
                "tool_domain_matched": selection.domain_matched,
                "tool_domain": selection.domain.value if selection.domain else None,
            }
        )
        tools = selection.tools
        tools_by_name = {tool.name: tool for tool in tools}
        parts = [f"Question:\n{question}"]
        if extra_context:
            parts.append(extra_context)
        content: str | list[dict] = "\n\n".join(parts)
        if image_url:
            content = [
                {"type": "text", "text": content},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        messages: list = [
            SystemMessage(
                content=(
                    "Decide whether this question needs any exact computation "
                    "(arithmetic, equation solving, unit conversion, or similar). "
                    "If so, call the matching tool(s) before replying. If nothing "
                    "needs a tool, reply with a short acknowledgement and no "
                    "tool calls."
                )
            ),
        ]
        if selection.notice:
            messages.append(SystemMessage(content=selection.notice))
        messages.append(HumanMessage(content=content))
        results: list[str] = []
        seen_calls: dict[tuple[str, str], str] = {}
        max_tool_rounds = get_tutor_settings().max_tool_rounds
        for _ in range(max_tool_rounds):
            try:
                reply = await self.gateway.chat(
                    messages,
                    model_chain=model_chain,
                    temperature=temperature,
                    tools=tools,
                    max_tokens=max_tokens,
                    config=config,
                )
            except GatewayError:
                logger.warning("No tool-capable model in chain; skipping tool context")
                break
            requested_calls = getattr(reply, "tool_calls", None)
            if not requested_calls:
                break
            messages.append(reply)
            for call in reply.tool_calls:
                signature = _tool_call_signature(call)
                if signature in seen_calls:
                    logger.warning(
                        "tool-context round: repeated call detected, replaying cached result: %s",
                        signature,
                    )
                    score_current_trace(
                        name=_TOOL_LOOP_DETECTED_SCORE,
                        value=call["name"],
                        data_type="CATEGORICAL",
                    )
                    observation = ToolMessage(
                        content=seen_calls[signature], tool_call_id=call["id"], name=call["name"]
                    )
                else:
                    observation = await self._run_tool_call(
                        call, tools_by_name, domain=selection.domain
                    )
                    seen_calls[signature] = observation.content
                results.append(f"{observation.name}: {observation.content}")
                messages.append(observation)
        return ("\n".join(results) if results else None), selection.domain
