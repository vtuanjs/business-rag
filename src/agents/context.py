"""Runtime-injectable configuration for the RAG chat graph.

Everything here is tunable per-deployment without redeploying code: which
model chain each capability uses, temperatures, and the system prompts
themselves. Prompt fields carry `langgraph_type: "prompt"` metadata so
LangGraph Studio/Platform renders them as editable prompt fields.
"""

import re

from pydantic import BaseModel, Field

from modules.summary import DEFAULT_SUMMARY_PROMPT
from prompts.loader import load_prompt

DEFAULT_CHAT_PROMPT = load_prompt("chat").prompt

_ATTACHED_IMAGE_STUB = re.compile(r"\n\n!\[attached image\]\([^)]*\)$")


def attach_image_stub(message: str, image_path: str) -> str:
    """The text persisted for a turn with an attached image: the message
    plus a plain markdown image reference, so `GET /chat/threads/{id}` can
    render a thumbnail on reload. `strip_attached_image_stub` removes this
    again before the text reaches the model — the model gets the real
    image via `chat_image_block` for the turn it was attached on, and a raw
    path lingering in this (or an earlier) turn's history text is not a
    `search_documents` citation, which is what tripped models into echoing
    it as a spurious source."""
    return f"{message}\n\n![attached image]({image_path})"


def strip_attached_image_stub(text: str) -> str:
    """Reverse of `attach_image_stub` — applied when building the
    model-facing message list, never on persisted/checkpointed state."""
    return _ATTACHED_IMAGE_STUB.sub("", text)


def _prompt_field(default: str, description: str) -> str:
    return Field(  # type: ignore[return-value]
        default=default,
        description=description,
        json_schema_extra={"langgraph_type": "prompt"},
    )


class RagContext(BaseModel):
    # Model chains: first entry primary, rest fallbacks. None -> gateway default.
    chat_model_chain: list[str] | None = None
    # Rolling-summary memory (agents.memory.condense_history).
    memory_model_chain: list[str] | None = None

    # An explicit *raw* tool-name override (by tools.TOOL_REGISTRY name) — a
    # narrow escape hatch from routing, not a domain allowlist.
    # tools.router.ToolRouter always runs full 2-layer routing across every
    # synced domain unless this is non-empty, in which case routing is
    # bypassed and exactly these names are bound instead (plus
    # search_documents, which is unconditional either way). Leave empty (the
    # default) for full-catalog routing.
    chat_tool_names: list[str] = Field(default_factory=list)

    # Guardrails (by ai_gateway.guardrails.GUARDRAIL_REGISTRY name) run on
    # user-supplied input before the model is called. Empty -> no checks.
    chat_guardrail_names: list[str] = Field(default_factory=list)

    # A LangChain image content block (see ai_gateway.multimodal.
    # image_content_block) for an image attached to the newest chat turn.
    # Set per-invocation by api/app.py, which is the only layer allowed to
    # touch storages.ObjectStore — never persisted, since context (unlike
    # state.messages) isn't checkpointed. RagFlow.chat_reply attaches it to
    # the newest message for the gateway call only.
    chat_image_block: dict | None = None

    # ACL principals for this caller, as `(principal_type, principal_id)`
    # tuples (`storages.postgres.models.DocumentAclPrincipalType` values) —
    # scopes `search_documents`'s retrieval to documents this caller can
    # see. Set per-invocation by `api.service` from the authenticated user
    # (never persisted, like `chat_image_block`). `None` (the default) means
    # unscoped/internal, e.g. an eval run with no real caller.
    principal_ids: list[tuple[str, str]] | None = None

    # Document ids to scope `search_documents` retrieval to, set per-invocation
    # by `api.service` from the request body (web's "Document" header
    # dropdown) — never persisted, like `chat_image_block`/`principal_ids`.
    # `None`/empty means unscoped: search every document the caller's
    # `principal_ids` can see.
    document_ids: list[str] | None = None

    chat_temperature: float = 0.3
    memory_temperature: float = 0.0

    # Output-length caps, per task. None -> provider default (uncapped).
    # 4096 gives a detailed grounded answer room to finish rather than
    # truncating mid-sentence; every chain model's own completion ceiling is
    # >= 8192, and `model_selection.clamp_max_tokens` clamps this down per
    # attempt for any model that publishes a lower one, so it's a safe cap.
    chat_max_tokens: int | None = 4096
    memory_max_tokens: int | None = 1024

    # When a chat answer stops because it hit `chat_max_tokens` (not because
    # it was finished), auto-continue it up to this many extra model calls,
    # re-prompting the *same* model that produced the truncated part so the
    # continuation doesn't switch provider/style mid-answer. 0 (the default)
    # is off — truncation just ends the answer, cheap and predictable. Raise
    # it only when occasional genuinely-long answers must complete verbatim;
    # each continuation re-sends the prompt + prior output as input tokens,
    # so it is not free. See `RagFlow._continue_if_truncated*`.
    chat_max_continuations: int = 0

    chat_system_prompt: str = _prompt_field(
        DEFAULT_CHAT_PROMPT, "Business-knowledge RAG chat persona"
    )
    memory_system_prompt: str = _prompt_field(
        DEFAULT_SUMMARY_PROMPT, "Rolling chat-history summary for long threads"
    )
