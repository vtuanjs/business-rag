"""'Stay on document' pin confirmation: decides whether a reply to the ask
notice (`agents.flows.rag_flow._handle_document_focus`) means the user wants
to stay focused on the candidate document — either an explicit agreement or
simply continuing to ask about the same document/topic, which counts as an
implicit yes so the user is never asked twice. Replaces a keyword-only check
(`pkg.utils.is_affirmative_reply`) with a real classification, since "yes" is
far from the only way a user confirms.
"""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt
from settings import get_settings
from task_type import TaskType

DEFAULT_DOCUMENT_FOCUS_CONFIRM_PROMPT = load_prompt("document_focus_confirm").prompt


class DocumentFocusConfirmInput(BaseModel):
    # The assistant's own prior turn — the message that actually named the
    # candidate document (per `_ASK_FOCUS_NOTICE_TEMPLATE`) — rather than a
    # bare title, so the classifier has real context to judge continuity
    # against instead of just an id-shaped label.
    previous_answer: str
    message: str


class DocumentFocusConfirmOutput(BaseModel):
    # Reasoning first so the verdict is conditioned on it (same idiom as
    # `RouterOutput`/`JudgeModule`), not the other way round.
    reasoning: str
    confirmed: bool = Field(
        description="Whether the message confirms staying focused on the document the "
        "assistant's previous message offered to focus on — either an explicit agreement, "
        "or by continuing to ask about that same document/topic."
    )


class DocumentFocusConfirmModule(BaseModule[DocumentFocusConfirmInput, DocumentFocusConfirmOutput]):
    output_schema = DocumentFocusConfirmOutput

    def render_input(self, data: DocumentFocusConfirmInput) -> str:
        return (
            f"Assistant's previous message:\n{data.previous_answer}\n\n"
            f"User's next message:\n{data.message}"
        )


def default_document_focus_confirm_config(model_chain: list[str] | None) -> ModuleConfig:
    return ModuleConfig(
        model_chain=model_chain,
        system_prompt=DEFAULT_DOCUMENT_FOCUS_CONFIRM_PROMPT,
        temperature=0.0,
        max_tokens=get_settings().task_max_tokens.get(TaskType.DOCUMENT_FOCUS_CONFIRM),
    )
