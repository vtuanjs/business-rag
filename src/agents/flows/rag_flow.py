"""Multi-step LLM orchestration for the RAG chat, kept out of graph.py so the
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

from agents.context import RagContext, strip_attached_image_stub
from agents.memory import condense_history, dedupe_replayed_turns
from observability.otel import (
    observe,
    score_current_trace,
    span,
    update_current_observation,
    update_current_span,
)
from agents.state import RagState
from status import StatusStage, emit_status, emit_token
from ai_gateway import (
    AIGateway,
    GatewayError,
    context_window_for,
    estimate_tokens,
    get_gateway,
    get_last_call_usage,
    was_truncated,
)
from ai_gateway.guardrails import GUARDRAIL_REGISTRY, GuardrailName, resolve_guardrails
from pkg.utils import message_content_text, short_hash
from settings import get_settings
from tool_names import DomainToolName
from tools import (
    TOOL_REGISTRY,
    resolve_tools,
    search_document_ids_var,
    search_history_context_var,
    search_principal_ids_var,
)
from tools.router import ToolRouter, ToolSelection, VerifyRouteResult
from storages.postgres.models import SpanKind

logger = logging.getLogger(__name__)

# Fixed refusal for guardrail-blocked input — a constant so evals and tests
# can detect the block deterministically instead of pattern-matching prose.
GUARDRAIL_REFUSAL = "I can't help with that request."

# Control string (not a persona prompt, cf. GUARDRAIL_REFUSAL) appended as a
# user turn to resume an answer the model cut off at the token cap — see the
# `_continue_if_truncated*` helpers, gated by `RagContext.chat_max_continuations`.
_CONTINUATION_NUDGE = (
    "Continue your previous answer from exactly where it stopped. Do not repeat "
    "any text you already wrote, and do not add any preamble or restatement."
)


def _verify_reject_nudge(reasoning: str) -> str:
    """Model-facing nudge appended after `ToolRouter.verify_and_route` rejects
    a streamed round's draft (round > 0, already shown to the client).
    Tells the model what's missing so the next round's tool call (if any)
    targets it, rather than repeating the same draft."""
    return (
        f"Your answer above was judged incomplete: {reasoning}. Continue — call "
        "another tool if one can supply what's missing — and give a complete "
        "answer to the full original request."
    )


# When the router confidently matched a business-data domain, force the
# round-0 model call to actually call a tool instead of answering directly.
# This defends against weak fallback models (e.g. the free last-resort chain
# link reached once every paid provider is over budget) that ignore the
# "tool use is mandatory" system prompt. LangChain normalizes "required" per
# provider.
_FORCE_TOOL_CHOICE = "required"

# Score emitted on every confident domain match: 1.0 when the model called a
# tool on its own, 0.0 when it didn't. Averaged across traces this is the
# tool-compliance rate — tracked for free (deterministic, no judge model).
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
# would otherwise be invisible on the trace.
_TOOL_LOOP_DETECTED_SCORE = "tool_loop_detected"

# Per-tool-result cap when rendering `_tool_progress_context` for the
# per-round re-route call — keeps a chatty tool (e.g. a large query_data
# result) from ballooning the router's prompt every round.
_TOOL_PROGRESS_RESULT_CHARS = 300

# How much conversation to hand `search_history_context_var` (query
# expansion/HyDE's disambiguation context, see its docstring): the last few
# turns before the current one, each capped in length — enough to name a
# referent from a couple of turns back without ballooning the (cheap,
# LIGHT-tier) query-expansion prompt.
_QUERY_EXPANSION_HISTORY_TURNS = 4
_QUERY_EXPANSION_HISTORY_TURN_CHARS = 240


def _tool_call_signature(call: dict) -> tuple[str, str]:
    return call["name"], json.dumps(call.get("args", {}), sort_keys=True, default=str)


def _length_metadata(truncated: bool) -> dict:
    """`response_metadata` that makes `ai_gateway.was_truncated` read True —
    stamped on a streamed reply reconstructed from `StreamChunk`s so the
    continuation loop sees the same signal a buffered `gateway.chat` reply
    carries natively. Empty when not truncated (nothing to record)."""
    return {"finish_reason": "length"} if truncated else {}


class RagFlow:
    def __init__(self, state: RagState, context: RagContext, gateway: AIGateway | None = None):
        self.state = state
        self.context = context
        self.gateway = gateway or get_gateway()
        # 2-layer tool routing: narrows chat's granted domain tools to the
        # relevant raw tools per query (see tools.router). Shares this
        # flow's gateway so its Layer-1 router call rides the same fallback
        # chain (and the same stub in tests).
        self.tool_router = ToolRouter(gateway=self.gateway)
        # Which model actually answered this turn (post-fallback) — read via
        # `_track_answering_model` right after each gateway call, used only to
        # resolve `context_window` in `_finalize_usage` below.
        self._last_model_id: str | None = None

    def _track_answering_model(self) -> None:
        """Record which model served the latest `chat()`/`stream()` call this
        turn — must be called immediately after each such call, before
        another gateway call on this task overwrites
        `ai_gateway.get_last_call_usage()`'s contextvar. Only the model id is
        used (for `context_window` below); token counts come from the
        conversation's own content, not provider billing — see
        `_finalize_usage`."""
        usage = get_last_call_usage()
        if usage is not None:
            self._last_model_id = usage.model_id

    def _finalize_usage(self, history: list, produced: list) -> None:
        """Recomputes `state.total_tokens_used` from scratch every turn — an
        estimate of the whole thread's content (every user turn plus every
        assistant reply, `history` plus this turn's newly `produced`
        messages) — rather than summing each gateway call's provider-billed
        input/output tokens: a call's billed input already includes the
        entire history as its prompt, so summing across calls (let alone
        across turns) would multiply-count the same messages instead of
        measuring the conversation's actual size. `context_window` is the
        last-answering model's published context-window ceiling — the
        denominator `total_tokens_used` is approaching."""
        content_messages = [*history, *produced]
        chars = sum(
            len(self._content_text(m.content))
            for m in content_messages
            if isinstance(m, (HumanMessage, AIMessage))
        )
        self.state.total_tokens_used = estimate_tokens(chars)
        if self._last_model_id is not None:
            self.state.context_window = context_window_for(self._last_model_id)

    @observe(name="chat_reply", kind=SpanKind.CHAT)
    async def chat_reply(self, *, config: dict | None = None) -> list[BaseMessage]:
        """One conversational turn over the accumulated message history.

        Runs a bounded tool loop (Reason -> Act -> Observe): the model may
        request registered tools (always including `search_documents`), we
        execute them and feed results back until it produces a final answer
        or the round budget runs out. Returns every message produced this
        turn (tool-call requests, tool results, final reply) so the graph
        can persist the full trajectory on the thread.
        """
        score_current_trace(
            name=_PROMPT_VERSION_SCORE,
            value=short_hash(self.context.chat_system_prompt),
            data_type="CATEGORICAL",
        )
        # `search_documents` is a module-level tool singleton with no
        # per-call channel of its own for caller context — the contextvar is
        # how this turn's ACL principals reach it (see `principal_ids_var`'s
        # docstring). Set for the lifetime of this async task; a concurrent
        # turn runs in its own task with its own contextvar copy.
        search_principal_ids_var.set(self.context.principal_ids)
        search_document_ids_var.set(self.context.document_ids)
        # Drop an adjacent duplicate human turn (a Hatchet Replay re-runs a
        # finished turn and appends a second copy rather than overwriting it,
        # ADR 0020) for the prompt only — the checkpointer keeps the duplicate.
        # A stable function of the append-only log, so the fold cursor
        # (condensed_message_count) below still aligns with it turn to turn.
        history = dedupe_replayed_turns(list(self.state.messages))
        # See `search_history_context_var`'s docstring: gives query
        # expansion/HyDE a chance to disambiguate a follow-up whose upstream
        # tool-call rewrite is still ambiguous. Set from the raw history
        # (not the post-fold `recent` computed below) so it doesn't depend on
        # where this turn happens to land relative to a memory fold.
        search_history_context_var.set(self._recent_turns_context(history))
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
        # summarized. Persisted back onto self.state so the caller (graph.py's
        # chat node) can checkpoint it for next turn.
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
        messages: list = [SystemMessage(content=self.context.chat_system_prompt)]
        if summary:
            messages.append(SystemMessage(content=f"Conversation so far (summary):\n{summary}"))
        messages.extend(recent)
        self._strip_attachment_stubs(messages)
        self._attach_image_for_this_call(messages)
        produced: list[BaseMessage] = []
        # Maps a tool call's (name, args) signature to the content it already
        # produced this turn — a repeat of the same call replays that cached
        # result instead of re-executing, since it's a stuck loop, not new
        # information.
        seen_calls: dict[tuple[str, str], str] = {}
        # Guards against a non-compliant model repeating the identical draft
        # after a rejection (round budget would otherwise burn re-verifying
        # the same text) — accept on the second occurrence rather than loop.
        last_rejected_text: str | None = None
        # True once any round's routing has confidently matched a tool
        # domain — gates the verify-and-route call below so it only engages
        # when 2-layer routing was actually in play this turn, not for a
        # plain search_documents-only reply or a task pinned to explicit
        # `raw_tool_names` (routing bypassed entirely, so there's no "did we
        # stop routing too early" question to ask).
        any_domain_matched = False
        # Set by `ToolRouter.verify_and_route` when it rejects a round's
        # draft: the next round's tools it picked in that same LLM call, so
        # the round after a rejection skips its own classify call entirely
        # (one round-trip instead of a verify call plus a fresh reclassify).
        # `None` means "classify fresh at the top of this round" — true on
        # round 0 and any round following one that actually ran a tool.
        pending_selection: ToolSelection | None = None

        emit_status(StatusStage.ORCHESTRATING)
        max_tool_rounds = get_settings().max_tool_rounds
        notice_injected = False
        for round_num in range(max_tool_rounds):
            logger.debug(
                "tool-loop round %d: model_chain=%s", round_num, self.context.chat_model_chain
            )
            if round_num > 0:
                emit_status(StatusStage.ANSWERING)
            if pending_selection is not None:
                selection = pending_selection
                pending_selection = None
            else:
                # Re-route every round rather than once per turn: a query
                # that needs two different domains' tools (e.g. a data
                # lookup, then a calculation on the result) only reveals its
                # second need once the first tool has actually run —
                # routing once up front would bind only the first domain's
                # tools for the whole turn and leave the second one
                # permanently unreachable. `context` carries what earlier
                # rounds already produced so the router can pick a
                # *different* domain, or none, once earlier needs are
                # satisfied.
                selection = await self._resolve_chat_tools(
                    history, context=self._tool_progress_context(produced)
                )
            if selection.domain_matched:
                any_domain_matched = True
            tools = selection.tools
            tools_by_name = {tool.name: tool for tool in tools}
            if round_num == 0 and selection.notice and not notice_injected:
                messages.insert(1, SystemMessage(content=selection.notice))
                notice_injected = True
            # One span per round groups that round's model call together with
            # whatever tool executions it triggers — without it, a multi-round
            # trace is a flat list of model-attempt/tool_call spans with no
            # visual grouping of which call belongs to which round. The final
            # answer (if this round produces one) is recorded as an
            # observation on this span too — see `final_reply` below, which
            # defers the *turn*-level `chat_reply` observation until after
            # this `with` block exits, so that one still lands on the parent.
            final_reply: AIMessage | None = None
            # Only force on round 0: after a tool has run, the model must be
            # free to compose its reply from the result.
            force_tool = selection.domain_matched and round_num == 0
            with span(f"chat_round:{round_num}", kind=SpanKind.FLOW_METHOD):
                update_current_span(
                    metadata={
                        "round": round_num,
                        "streamed": round_num > 0,
                        "tool_choice_forced": force_tool,
                        "tools_offered": [tool.name for tool in tools],
                        "tool_domain_matched": selection.domain_matched,
                        "tool_domain": selection.domain.value if selection.domain else None,
                    }
                )
                try:
                    if round_num > 0:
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
                    # No tool-capable model available (e.g. keyless local dev
                    # on a tiny Ollama model) — degrade to plain chat.
                    logger.warning("No tool-capable model in chain; answering without tools")
                    break
                self._track_answering_model()
                requested_calls = getattr(reply, "tool_calls", None)
                if round_num == 0 and selection.domain_matched:
                    # Deterministic, judge-free quality signal: on a confident
                    # domain match, did the model call a tool itself (1.0) or
                    # not (0.0)? The average across sessions is the
                    # tool-compliance rate — measured for free, no model cost.
                    score_current_trace(
                        name=_TOOL_COMPLIANCE_SCORE,
                        value=1.0 if requested_calls else 0.0,
                        data_type="NUMERIC",
                        comment=query[:_SCORE_COMMENT_MAX_CHARS],
                    )
                update_current_span(
                    metadata={
                        "requested_tools": [call["name"] for call in requested_calls]
                        if requested_calls
                        else []
                    }
                )
                if not requested_calls:
                    logger.debug(
                        "tool-loop round %d: final answer, no tool calls requested", round_num
                    )
                    # Round 0 is a buffered `gateway.chat` (nothing streamed to
                    # the client yet, so continue buffered); later rounds came
                    # through `_stream_round`, so continue streaming so the tail
                    # keeps flowing to the client live.
                    if round_num == 0:
                        reply = await self._continue_if_truncated_buffered(messages, reply, config)
                    else:
                        reply = await self._continue_if_truncated_streamed(messages, reply, config)
                    reply = await self._redact_output_pii(reply)
                    draft_text = self._content_text(reply.content)
                    result = await self._verify_and_route_draft(
                        query=query,
                        produced=produced,
                        draft_text=draft_text,
                        domain_matched=any_domain_matched,
                    )
                    if result is None or result.complete or draft_text == last_rejected_text:
                        # Accepted — either verify was skipped/says it's
                        # complete, or the model repeated the same rejected
                        # draft again (a non-compliant model isn't going to
                        # do better with a third nudge, so stop burning the
                        # round budget).
                        final_reply = reply
                        update_current_span(
                            metadata={
                                "outcome": "final_answer_after_repeat"
                                if result is not None and not result.complete
                                else "final_answer"
                            }
                        )
                    else:
                        update_current_span(
                            metadata={
                                "outcome": "verify_rejected",
                                "verify_reasoning": result.reasoning,
                            }
                        )
                        logger.info(
                            "tool-loop round %d: verify rejected draft answer: %s",
                            round_num,
                            result.reasoning,
                        )
                        last_rejected_text = draft_text
                        # The same LLM call that rejected this draft already
                        # picked the next round's tools — skip that round's
                        # own classify call entirely.
                        pending_selection = result.selection
                        if round_num > 0:
                            # Already streamed live to the client (see
                            # `_stream_round`) — keep it in history and nudge
                            # the model to continue from here rather than
                            # silently dropping what the user already saw.
                            messages.append(reply)
                            produced.append(reply)
                            messages.append(
                                HumanMessage(content=_verify_reject_nudge(result.reasoning))
                            )
                        # Round 0 is buffered — nothing reached the client,
                        # so the rejected draft is simply discarded.
                else:
                    update_current_span(metadata={"outcome": "tool_calls_requested"})
                    logger.info(
                        "tool-loop round %d: tool calls requested=%s",
                        round_num,
                        [call["name"] for call in requested_calls],
                    )
                    messages.append(reply)
                    produced.append(reply)
                    for call in reply.tool_calls:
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
                                content=seen_calls[signature],
                                tool_call_id=call["id"],
                                name=call["name"],
                            )
                        else:
                            observation = await self._run_tool_call(call, tools_by_name)
                            seen_calls[signature] = observation.content
                        logger.info(
                            "tool-loop round %d: tool %s result=%r",
                            round_num,
                            observation.name,
                            observation.content,
                        )
                        messages.append(observation)
                        produced.append(observation)
            if final_reply is not None:
                # Back on chat_reply's span now that the `with` block has
                # exited — same span this observation landed on before
                # chat_round existed.
                update_current_observation(
                    input=query, output=self._content_text(final_reply.content)
                )
                self._finalize_usage(history, [*produced, final_reply])
                return [*produced, final_reply]

        # Round budget exhausted (or no tools granted): final answer, no tools.
        logger.debug(
            "tool-loop: round budget exhausted or no tools; final answer without tools, "
            "model_chain=%s",
            self.context.chat_model_chain,
        )
        emit_status(StatusStage.ANSWERING)
        chunks: list[str] = []
        truncated = False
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
                if chunk.truncated:
                    truncated = True
        except GatewayError:
            logger.warning("Final post-tool-loop gateway call failed; no model available")
            raise
        self._track_answering_model()
        final = AIMessage(content="".join(chunks), response_metadata=_length_metadata(truncated))
        final = await self._continue_if_truncated_streamed(messages, final, config)
        update_current_observation(input=query, output=self._content_text(final.content))
        self._finalize_usage(history, [*produced, final])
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
        yields once the provider stream ends. Returned as a plain `AIMessage`
        so callers can treat it exactly like a buffered
        `gateway.chat(tools=...)` result."""
        chunks: list[str] = []
        tool_calls: list[dict] = []
        truncated = False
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
            if chunk.truncated:
                truncated = True
        self._track_answering_model()
        # Carry the truncation signal on the reconstructed message the same way
        # a buffered `gateway.chat` reply would, so `was_truncated` reads it
        # uniformly — only meaningful when the round produced no tool calls.
        return AIMessage(
            content="".join(chunks),
            tool_calls=tool_calls,
            response_metadata=_length_metadata(truncated),
        )

    def _pinned_continuation_chain(self) -> list[str] | None:
        """The single model that produced the reply we're about to continue
        (recorded by `_track_answering_model` right after that call) — so a
        continuation is served by the *same* model, never falling through the
        chain to a different provider/style mid-answer. `None` (no model
        recorded) means don't continue; a pinned model that's since gone
        unavailable raises `GatewayError`, handled by keeping the partial
        rather than switching."""
        return [self._last_model_id] if self._last_model_id is not None else None

    def _continuation_messages(self, messages: list, text: str) -> list:
        """Conversation for the next continuation call: the original prompt,
        the answer-so-far as an assistant turn, and the resume nudge."""
        return [*messages, AIMessage(content=text), HumanMessage(content=_CONTINUATION_NUDGE)]

    async def _continue_if_truncated_buffered(
        self, messages: list, reply: AIMessage, config: dict | None
    ) -> AIMessage:
        """Grow a buffered (non-streamed, round-0) final answer that stopped at
        the token cap, re-prompting the same model up to
        `chat_max_continuations` times. Nothing was streamed to the client on
        this path, so the concatenated text just rides the `done` event."""
        budget = self.context.chat_max_continuations
        if budget <= 0 or not was_truncated(reply):
            return reply
        pinned = self._pinned_continuation_chain()
        if pinned is None:
            return reply
        text = self._content_text(reply.content)
        for _ in range(budget):
            try:
                part = await self.gateway.chat(
                    self._continuation_messages(messages, text),
                    model_chain=pinned,
                    temperature=self.context.chat_temperature,
                    max_tokens=self.context.chat_max_tokens,
                    config=config,
                )
            except GatewayError:
                logger.warning("Continuation model %s unavailable; keeping partial answer", pinned)
                break
            self._track_answering_model()
            text += self._content_text(getattr(part, "content", ""))
            if not was_truncated(part):
                break
        return reply.model_copy(update={"content": text, "response_metadata": {}})

    async def _continue_if_truncated_streamed(
        self, messages: list, reply: AIMessage, config: dict | None
    ) -> AIMessage:
        """Grow a streamed final answer that stopped at the token cap, keeping
        the tail flowing live via `emit_token` so the client sees one
        continuous stream. Same same-model pinning and budget as the buffered
        variant."""
        budget = self.context.chat_max_continuations
        if budget <= 0 or not was_truncated(reply):
            return reply
        pinned = self._pinned_continuation_chain()
        if pinned is None:
            return reply
        text = self._content_text(reply.content)
        for _ in range(budget):
            chunks: list[str] = []
            truncated = False
            try:
                async for chunk in self.gateway.stream(
                    self._continuation_messages(messages, text),
                    model_chain=pinned,
                    temperature=self.context.chat_temperature,
                    max_tokens=self.context.chat_max_tokens,
                    config=config,
                ):
                    if chunk.text:
                        chunks.append(chunk.text)
                        emit_token(chunk.text)
                    if chunk.truncated:
                        truncated = True
            except GatewayError:
                logger.warning("Continuation model %s unavailable; keeping partial answer", pinned)
                break
            self._track_answering_model()
            text += "".join(chunks)
            if not truncated:
                break
        return reply.model_copy(update={"content": text, "response_metadata": {}})

    async def _resolve_chat_tools(
        self, history: list, *, context: str | None = None
    ) -> ToolSelection:
        """Pick this round's tools via 2-layer routing over the latest user
        message (see `ToolRouter.select_tools`). Called once per tool-loop
        round — `context` (this turn's tool results so far, `None` on round
        0) is what lets the router confirm a different domain each round
        instead of being stuck with round 0's pick for the whole turn."""
        query = self._latest_user_text(history)
        if not query:
            # Can't embed nothing to route on — resolve any raw-tool-name
            # override as-is, still with search_documents always available.
            search_documents = TOOL_REGISTRY[DomainToolName.SEARCH_DOCUMENTS]
            return ToolSelection(
                tools=[*resolve_tools(self.context.chat_tool_names), search_documents]
            )
        return await self.tool_router.select_tools(
            query=query, raw_tool_names=self.context.chat_tool_names, context=context
        )

    @staticmethod
    def _tool_progress_context(produced: list[BaseMessage]) -> str | None:
        """Render this turn's tool results so far (if any) as text for the
        router's `RouterInput.context` — `None` on round 0, before any tool
        has run. Bounded per result so a chatty tool can't blow up the
        routing prompt; only `ToolMessage`s matter here, the `AIMessage`
        tool-call requests interleaved with them add nothing the router
        needs beyond what search_documents already saw."""
        lines = [
            f"- {message.name}: {message.content[:_TOOL_PROGRESS_RESULT_CHARS]}"
            for message in produced
            if isinstance(message, ToolMessage) and isinstance(message.content, str)
        ]
        if not lines:
            return None
        return "Tool results so far this turn:\n" + "\n".join(lines)

    @classmethod
    def _recent_turns_context(cls, history: list[BaseMessage]) -> str | None:
        """The last few turns before the current one, rendered as plain text
        for `search_history_context_var` — query expansion/HyDE's
        disambiguation context (see its docstring). Excludes the newest
        human turn (already passed as `query` itself); `None` if there's no
        prior turn to show."""
        prior = history[:-1] if history and isinstance(history[-1], HumanMessage) else history
        turns = [message for message in prior if isinstance(message, (HumanMessage, AIMessage))]
        lines = [
            f"{'Human' if isinstance(message, HumanMessage) else 'Assistant'}: "
            f"{cls._content_text(message.content)[:_QUERY_EXPANSION_HISTORY_TURN_CHARS]}"
            for message in turns[-_QUERY_EXPANSION_HISTORY_TURNS:]
            if cls._content_text(message.content)
        ]
        return "\n".join(lines) if lines else None

    @staticmethod
    def _content_text(content: object) -> str:
        """Plain text of a message's content, dropping non-text parts of the
        multimodal content-list shape (text + image blocks)."""
        return message_content_text(content)

    @classmethod
    def _latest_user_text(cls, messages: list) -> str:
        """The newest human turn's text — the routing query."""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return cls._content_text(message.content)
        return ""

    def _strip_attachment_stubs(self, messages: list) -> None:
        """Strip `agents.context.attach_image_stub`'s `![attached image](...)`
        text out of every `HumanMessage` before this turn's model call —
        for this gateway call only (mirrors `_attach_image_for_this_call`'s
        replace-don't-mutate approach, so `self.state.messages` is
        untouched). That stub exists purely so `GET /chat/threads/{id}` can
        render a thumbnail on reload; the model never needs the raw path —
        the current turn's image reaches it via `chat_image_block` instead
        — and a stray path sitting in the text confused models into echoing
        it back as a bogus `search_documents` citation."""
        for i, message in enumerate(messages):
            if isinstance(message, HumanMessage) and isinstance(message.content, str):
                stripped = strip_attached_image_stub(message.content)
                if stripped != message.content:
                    messages[i] = HumanMessage(content=stripped)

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

    async def _run_tool_call(self, call: dict, tools_by_name: dict[str, BaseTool]) -> ToolMessage:
        """Emit status for one requested tool call, execute it, and return
        the observation."""
        name = call["name"]
        emit_status(StatusStage.CALLING_TOOL, tool=name)
        content = await self._execute_tool(tools_by_name, name, call["args"])
        return ToolMessage(content=content, tool_call_id=call["id"], name=name)

    @observe(name="tool_call", kind=SpanKind.TOOL)
    async def _execute_tool(self, tools_by_name: dict[str, BaseTool], name: str, args: dict) -> str:
        # Span starts named "tool_call" (the `@observe` default, since the
        # tool name isn't known until the call arrives) — rename it here so
        # the trace waterfall shows which tool actually ran.
        update_current_span(name=f"tool_call:{name}", metadata={"tool_name": name})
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

    async def _redact_output_pii(self, reply: AIMessage) -> AIMessage:
        """PII-redact a fully-buffered reply before it's shown to the user
        (ai_gateway.guardrails' documented "planned next: an output pass").
        Only ever called on the round-0 direct-answer path, which is a
        single buffered `gateway.chat` call — nothing has reached the client
        yet, so rewriting here actually protects them. The two streamed
        paths (`_stream_round`, the post-loop-budget stream) already relay
        tokens live via `emit_token` before this method could run; redacting
        the persisted message afterward would silently diverge from what the
        user already saw on the wire, which is worse than not redacting, so
        those paths are deliberately left alone. Injection filtering isn't
        run here — that guardrail only makes sense on user input, not the
        model's own answer."""
        if GuardrailName.PII_REDACTOR not in self.context.chat_guardrail_names:
            return reply
        text = self._content_text(reply.content)
        if not text:
            return reply
        with span("output_guardrails", kind=SpanKind.GUARDRAIL):
            verdict = await GUARDRAIL_REGISTRY[GuardrailName.PII_REDACTOR].check(text)
            redacted = verdict.text != text
            update_current_span(metadata={"outcome": "redacted" if redacted else "passed"})
        if not redacted:
            return reply
        return reply.model_copy(update={"content": verdict.text})

    async def _verify_and_route_draft(
        self, *, query: str, produced: list[BaseMessage], draft_text: str, domain_matched: bool
    ) -> VerifyRouteResult | None:
        """Gate for `ToolRouter.verify_and_route`: judges a tool-call-free
        reply before `chat_reply` commits to it as the turn's final answer,
        and — in the same LLM call — picks the next round's tools if it
        doesn't. Returns `None` when the check is skipped entirely (verify
        disabled, unneeded, or an empty draft) — the caller treats that the
        same as an accepted/complete verdict.

        Skipped (no gateway call, no added latency) unless `domain_matched`
        — this round's or an earlier round's 2-layer routing confidently
        matched a tool domain this turn. That's deliberately narrower than
        "a tool ran": `search_documents`-only replies and tasks pinned to
        explicit `raw_tool_names` (routing bypassed entirely) have no
        "did routing stop too early" question to ask, so they pay nothing
        extra — this only engages for the domain-routing agent loop it was
        built to catch."""
        if not get_settings().verify_answer_enabled or not domain_matched or not draft_text:
            return None
        return await self.tool_router.verify_and_route(
            query=query,
            context=self._tool_progress_context(produced),
            draft_answer=draft_text,
        )

    @observe(name="input_guardrails", kind=SpanKind.GUARDRAIL)
    async def _apply_input_guardrails(self, history: list) -> AIMessage | None:
        """Run configured guardrails over the latest user message, rewriting
        it in place (e.g. PII placeholders). Returns a refusal message when
        a guardrail blocks — the model is never called in that case.

        Spanned because a block short-circuits the entire turn: without it the
        trace shows a `chat_reply` that made no model call, with nothing saying
        a guardrail is why."""
        guardrails = resolve_guardrails(self.context.chat_guardrail_names)
        if not guardrails or not history:
            return None
        content = getattr(history[-1], "content", None)
        if not isinstance(content, str):
            return None
        update_current_span(metadata={"guardrails": [g.name for g in guardrails]})
        for guardrail in guardrails:
            verdict = await guardrail.check(content)
            if not verdict.allowed:
                logger.warning("Guardrail %s blocked input: %s", guardrail.name, verdict.reason)
                update_current_span(metadata={"outcome": "blocked", "blocked_by": guardrail.name})
                return AIMessage(content=GUARDRAIL_REFUSAL)
            content = verdict.text
        rewritten = content != history[-1].content
        if rewritten:
            history[-1] = HumanMessage(content=content)
        # "rewritten" is the PII-redaction case — the turn proceeds, but on
        # text the user didn't type, which is worth seeing when a reply looks
        # like it answered a different question.
        update_current_span(metadata={"outcome": "rewritten" if rewritten else "passed"})
        return None
