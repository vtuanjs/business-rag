"""`DomainToolName`/`ToolDomain` on their own module directly under
`src/`, not inside `tools/`: any import of a `tools` submodule
runs `tools/__init__.py`, which imports `escalation`'s `agent.py`, which
needs `DomainToolName.ESCALATION` to name the registry entry it builds —
importing the enum from inside the package it's naming would be circular.
"""

from enum import StrEnum


class ToolDomain(StrEnum):
    """Catalog domain id a raw tool belongs to — the vocabulary the 2-layer
    router (`tools.router.ToolRouter`) always searches over (no
    per-task restriction), and the `domain_id` column the Layer-2 tool
    catalog (`storages.postgres.AiTool`) filters on before ranking by
    embedding similarity. One member per domain that owns raw tools;
    `escalation` is deliberately absent — it has no raw tools of its own and
    is the catch-all the router falls back to, not a retrievable domain.
    Also the type of `evals.runner.EvalCase.expected_tool_domain`,
    for grading "any raw tool from this domain" without going through a
    registry-name indirection."""

    MATH = "math"
    TEXT = "text"
    MEASUREMENT = "measurement"
    QUANT = "quant"
    DATETIME = "datetime"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"
    GEOMETRY = "geometry"
    FINANCE = "finance"
    COMPUTER_SCIENCE = "computer_science"
    FOREIGN_LANGUAGE = "foreign_language"


class DomainToolName(StrEnum):
    """The registry name a domain's tool is exposed under. Only `ESCALATION`
    remains a real, bindable tool (see each domain's former per-domain
    sub-agent removal in `tools.domain_agent`'s docstring, and the
    ACL removal in `tools.router`'s docstring) — every other
    domain's tools are selected and bound directly by the 2-layer router,
    with no domain-level registry name of their own anymore."""

    ESCALATION = "escalation_tools_agent"
