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

    @model_validator(mode="after")
    def validate_has_message(self) -> "RagState":
        if not self.messages:
            raise ValueError("RagState requires at least one message")
        return self
