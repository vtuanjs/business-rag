"""Guardrails layer: policy enforcement around model I/O.

Lives in `ai_gateway`, not the business-domain packages: a verdict is
text-in/text-out policy enforcement (PII redaction, prompt-injection
heuristics) with no RAG/business domain knowledge, so it belongs next to the
other generic AI-technology layers (gateway, tracing) rather than a
domain-specific one.

Input pass: PII redaction to typed placeholders and prompt-injection phrase
heuristics — both run before any tokens are spent. Output pass: PII
redaction only (re-checking the model's own reply for leaked PII before the
user sees it) — prompt-injection filtering doesn't apply to output, since
blocking the model's own answer for merely quoting back suspicious phrasing
would be a self-defeating refusal. Guardrails are the app's policy boundary,
independent of any prompt: a verdict is code-enforced, not requested from
the model.

Integration points: `RagFlow._apply_input_guardrails` (`agents`) runs the
configured guardrails on the latest user message before calling the gateway;
a blocked verdict returns a refusal without spending tokens.
`RagFlow._redact_output_pii` runs the PII redactor on the round-0
fully-buffered reply before it's returned — see that method's docstring for
why the two streamed reply paths are deliberately exempt. Which guardrails
each task gets is config (`RagSettings.task_guardrails`), mirroring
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
