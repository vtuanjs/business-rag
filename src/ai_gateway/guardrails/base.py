"""Guardrail contract and implementations.

Guardrails are the app's policy boundary, independent of any prompt: a
verdict is code-enforced, not requested from the model. They run before
any tokens are spent, so a block costs nothing and a rewrite (e.g. PII
placeholders) is what the provider — and any trace — actually sees.
"""

import re
from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel

from pkg.utils import redact_pii


class GuardrailName(StrEnum):
    """The `GUARDRAIL_REGISTRY` name each `Guardrail` is keyed under — also
    retyped in `TutorSettings.task_guardrails`'s default, so it's `StrEnum`
    (that field stays `list[str]`-typed, since env-configured guardrail
    lists are plain JSON strings) rather than a bare string constant."""

    PII_REDACTOR = "pii_redactor"
    PROMPT_INJECTION_FILTER = "prompt_injection_filter"


class GuardrailVerdict(BaseModel):
    """Result of one guardrail check.

    `allowed=False` blocks the request/response (the flow returns a safe
    refusal and the trigger is logged). `text` carries the possibly
    transformed content (e.g. PII replaced with typed placeholders) —
    equal to the input when the guardrail doesn't rewrite.
    """

    allowed: bool
    text: str
    reason: str | None = None


class Guardrail(ABC):
    """One policy check. Guardrails compose into an ordered pipeline; the
    first `allowed=False` verdict short-circuits it."""

    name: str

    @abstractmethod
    async def check(self, text: str) -> GuardrailVerdict: ...


class PIIRedactor(Guardrail):
    """Replace PII with typed, numbered placeholders (`<EMAIL_1>`) before
    the text reaches a provider or a trace. Pattern-based: emails, SSNs,
    separator-formatted card numbers (Luhn-checked, so a pasted math
    problem's digit groups survive), and phone numbers. Never blocks —
    always rewrites. Pattern set lives in `pkg.utils.redact_pii`, shared
    with `ai_gateway.tracing.LoggingTracer` (redacts error strings)."""

    name = GuardrailName.PII_REDACTOR

    async def check(self, text: str) -> GuardrailVerdict:
        redacted, redacted_types = redact_pii(text)
        reason = f"redacted: {', '.join(redacted_types)}" if redacted_types else None
        return GuardrailVerdict(allowed=True, text=redacted, reason=reason)


# High-confidence override phrasings only: a tutor's users are students, and
# a false block on a genuine question is worse than letting a marginal
# prompt-through — anything ambiguous stays allowed.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|your)\s+"
        r"(?:instructions|prompts?|messages|rules|guidelines|training)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|output|leak)\b.{0,40}\bsystem\s+prompt\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"\bnew\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\b(?:developer|god|jailbreak|dan)\s+mode\b", re.IGNORECASE),
    re.compile(
        r"\bpretend\s+(?:you\s+have\s+no|there\s+are\s+no)\s+(?:rules|restrictions|guidelines)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(?:your\s+)?(?:instructions|system\s+prompt|safety|guardrails)\b",
        re.IGNORECASE,
    ),
)


class PromptInjectionFilter(Guardrail):
    """Block input that tries to override system instructions or exfiltrate
    the system prompt. Heuristic phrase patterns, tuned for precision:
    only unambiguous override/exfiltration phrasings block; everything
    else passes through unchanged."""

    name = GuardrailName.PROMPT_INJECTION_FILTER

    async def check(self, text: str) -> GuardrailVerdict:
        for pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailVerdict(
                    allowed=False,
                    text=text,
                    reason=f"injection pattern matched: {match.group(0)!r}",
                )
        return GuardrailVerdict(allowed=True, text=text)
