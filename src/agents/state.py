"""Shared state for the RAG chat graph.

Checkpointing keeps the thread's message history (and rolling summary)
across invocations, so a client can send follow-up turns on the same
thread.
"""

from typing import Annotated, Any

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator


class RagState(BaseModel):
    # Free-form conversation.
    messages: Annotated[list[Any], add_messages] = Field(default_factory=list)
    # Rolling summary of turns condensed out of `messages` (see
    # agents.memory.condense_history). Plain overwrite (no reducer) — each
    # turn's summary replaces the last, persisted by the checkpointer like
    # everything else on this state.
    chat_summary: str | None = None
    # How many leading messages in `messages` have already been folded into
    # `chat_summary`. Lets each turn feed condense_history only the unfolded
    # tail instead of the whole ever-growing history — otherwise every turn
    # past `keep_recent_turns` re-condenses turns already summarized on a
    # prior call.
    condensed_message_count: int = 0
    # Estimated token size of the whole thread's content (every user turn
    # plus every assistant reply) — the numerator the web UI's context-window
    # ring divides by `context_window`. Recomputed from scratch each turn by
    # RagFlow._finalize_usage (character-count estimate over `messages`), not
    # summed from provider-billed per-call tokens: a call's billed input
    # already includes the whole history as its prompt, so adding that across
    # calls/turns would multiply-count the same messages instead of measuring
    # the conversation's actual size.
    total_tokens_used: int = 0
    # The most recently used model's published context window (see
    # ai_gateway.context_window_for), i.e. the ring's denominator. Persisted
    # (not recomputed from context) so a client reconnecting mid-thread still
    # gets a value without needing to know which model last answered.
    context_window: int | None = None
    # "Stay on document": the document ids this thread is currently pinned
    # to. Empty means unrestricted (search the whole visible corpus); once
    # non-empty, `search_documents` scopes retrieval to just these documents
    # (see agents.flows.rag_flow._handle_document_focus).
    document_ids: list[str] = Field(default_factory=list)
    # A document detected as a pin candidate (a confident single-document
    # match not yet in `document_ids`) awaiting either an explicit user
    # confirmation or enough consecutive turns on the same document to
    # auto-pin without one. `None` when nothing is pending.
    pending_document_id: str | None = None
    # `pending_document_id`'s display title, carried across turns so
    # `modules.document_focus_confirm` has something to show the classifier
    # next turn — `DocumentFocusSignal.title` itself isn't persisted, only
    # the id is otherwise. `None` alongside `pending_document_id` when
    # nothing is pending, or when a candidate had no known title.
    pending_document_title: str | None = None
    # Consecutive turns `pending_document_id` has kept matching while
    # unconfirmed — reset whenever the candidate changes or gets pinned.
    pending_document_streak: int = 0

    @model_validator(mode="after")
    def validate_has_message(self) -> "RagState":
        if not self.messages:
            raise ValueError("RagState requires at least one message")
        return self
