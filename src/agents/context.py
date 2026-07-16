"""Runtime-injectable configuration for the RAG chat graph.

Everything here is tunable per-deployment without redeploying code: which
model chain each capability uses, temperatures, and the system prompts
themselves. Prompt fields carry `langgraph_type: "prompt"` metadata so
LangGraph Studio/Platform renders them as editable prompt fields.
"""

from pydantic import BaseModel, Field

from modules.summary import DEFAULT_SUMMARY_PROMPT
from prompts.loader import load_prompt

DEFAULT_CHAT_PROMPT = load_prompt("chat").prompt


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

    chat_temperature: float = 0.3
    memory_temperature: float = 0.0

    # Output-length caps, per task. None -> provider default (uncapped).
    chat_max_tokens: int | None = 2048
    memory_max_tokens: int | None = 1024

    chat_system_prompt: str = _prompt_field(
        DEFAULT_CHAT_PROMPT, "Business-knowledge RAG chat persona"
    )
    memory_system_prompt: str = _prompt_field(
        DEFAULT_SUMMARY_PROMPT, "Rolling chat-history summary for long threads"
    )
