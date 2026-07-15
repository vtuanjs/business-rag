"""Task identifiers for per-task model routing.

Each capability the tutor serves (chat, hints, solutions, ...) can be pinned
to its own model chain via settings.TutorSettings. New capabilities
register here instead of introducing another ad hoc string scattered across
the codebase.
"""

from enum import Enum


class TaskType(str, Enum):
    CHAT = "chat"
    HINT = "hint"
    SOLUTION = "solution"
    # Not a user-facing capability: the LLM-as-judge scoring eval criteria
    # (modules.judge). Registered here so its model chain routes
    # through the same config as everything else.
    JUDGE = "judge"
    # Not a user-facing capability: rolling chat-history summarization
    # (modules.summary), called from TutorFlow.chat_reply.
    MEMORY = "memory"
    # Not a user-facing capability of its own: the escalation tool domain's
    # stronger-model, thinking-mode fallback when no domain tool domain
    # covers a computational question (tools.escalation).
    ESCALATION = "escalation"
    # Not a user-facing capability of its own: the Layer-1 intent classifier
    # of the 2-layer tool router (modules.router / tools.
    # router) that picks which tool domain a request belongs to. A fast, cheap
    # classification task — routed through the LIGHT tier by default.
    ROUTER = "router"
