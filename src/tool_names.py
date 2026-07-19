"""`DomainToolName`/`ToolDomain` on their own module directly under
`src/`, not inside `tools/`: any import of a `tools` submodule
runs `tools/__init__.py`, which imports the documents domain's tool module,
which needs `DomainToolName.SEARCH_DOCUMENTS` to name the registry entry it
builds — importing the enum from inside the package it's naming would be
circular.
"""

from enum import StrEnum


class ToolDomain(StrEnum):
    """Catalog domain id a raw tool belongs to — the vocabulary the 2-layer
    router (`tools.router.ToolRouter`) always searches over (no
    per-task restriction), and the `domain_id` column the Layer-2 tool
    catalog (`storages.postgres.AiTool`) filters on before ranking by
    embedding similarity. One member per domain that owns raw tools;
    `search_documents` is deliberately absent — it has no domain of its own
    and is unconditionally bound on every call rather than being a
    retrievable domain. Also the type of
    `evals.runner.EvalCase.expected_tool_domain`, for grading "any raw tool
    from this domain" without going through a registry-name indirection."""

    DATA = "data"
    CALENDAR = "calendar"
    MATH = "math"


class DomainToolName(StrEnum):
    """The registry name a domain's tool is exposed under.
    `SEARCH_DOCUMENTS` is the one tool bound unconditionally by
    `tools.router.ToolRouter` on every call, regardless of routing outcome —
    the core RAG capability, not something routing should gate. Every other
    domain's tools are selected and bound directly by the 2-layer router,
    with no domain-level registry name of their own."""

    SEARCH_DOCUMENTS = "search_documents"
