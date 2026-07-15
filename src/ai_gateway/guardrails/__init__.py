"""Guardrails layer: policy enforcement around model I/O.

Lives in `ai_gateway`, not the tutor-domain packages: a verdict is text-in/text-out policy
enforcement (PII redaction, prompt-injection heuristics) with no tutor
domain knowledge, so it belongs next to the other generic AI-technology
layers (gateway, tracing) rather than the tutoring-specific one.

Input pass (implemented): PII redaction to typed placeholders and
prompt-injection phrase heuristics — both run before any tokens are spent.
Planned next (ai.md §4): denied-topic filtering on input, and an output
pass (PII re-check, topic filter, grounding check for hint/solution)
before the user sees anything. Guardrails are the app's policy boundary,
independent of any prompt: a verdict is code-enforced, not requested from
the model.

Integration point: `TutorFlow.chat_reply` (`agents`) runs the configured
guardrails on the latest user message before calling the gateway; a blocked
verdict returns a refusal without spending tokens. Which guardrails each
task gets is config (`TutorSettings.task_guardrails`), mirroring
`task_tools` — the registry below is the whitelist.
"""

from ai_gateway.guardrails.base import (
    Guardrail,
    GuardrailName,
    GuardrailVerdict,
    PIIRedactor,
    PromptInjectionFilter,
)

GUARDRAIL_REGISTRY: dict[GuardrailName, Guardrail] = {
    guardrail.name: guardrail for guardrail in (PIIRedactor(), PromptInjectionFilter())
}


def resolve_guardrails(names: list[str] | None) -> list[Guardrail]:
    """Map configured guardrail names to instances, ignoring unknown names."""
    if not names:
        return []
    return [GUARDRAIL_REGISTRY[name] for name in names if name in GUARDRAIL_REGISTRY]


__all__ = [
    "GUARDRAIL_REGISTRY",
    "Guardrail",
    "GuardrailName",
    "GuardrailVerdict",
    "PIIRedactor",
    "PromptInjectionFilter",
    "resolve_guardrails",
]
