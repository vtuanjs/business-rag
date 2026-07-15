"""Tools layer: external capabilities the model can request during a call.

Each domain lives in its own package below (`math/`, `text/`,
`measurement/`, `quant/`, `datetime/`, `physics/`, `chemistry/`,
`geometry/`, `finance/`, `computer_science/`, `foreign_language/`), each with:
- `tools.py` — the raw `@tool`s, typed schema + selection-prompt docstring,
  and the domain's `RAW_TOOLS` list (the single source of that ordering)
- `__init__.py` — exposes `RAW_TOOLS`, the thing this module assembles the
  registry and the Layer-2 catalog from

`escalation/` is the one domain that still has a "domain tool" in the old
sense: it has no `tools.py`/raw tools of its own — its `agent.py` wraps a
stronger-model, thinking-mode fallback behind `escalation_tools_agent`
(built with `domain_agent.make_domain_tool`), the catch-all the orchestrator
delegates to when no domain's tools cover a computational question. Every
other domain's tools are selected and bound directly by the 2-layer router
(`tools.router.ToolRouter`) — there is no per-domain sub-agent
anymore (see `domain_agent.py`'s docstring for why that was removed).

`TOOL_REGISTRY` holds every raw tool plus `escalation_tools_agent` by name.
There is no per-task domain allowlist: `tools.router.ToolRouter`
always routes across every domain in `RAW_TOOLS_BY_DOMAIN`, picking the
relevant one per query via embedding search + LLM confirmation.
`settings.TutorSettings.task_tools` is a narrow escape hatch, not
a grant list — an explicit raw tool-name override that bypasses routing
entirely when non-empty (see `tools.router`'s module docstring).

The model only *requests* a call; execution happens in TutorFlow's bounded
tool loop, and this registry is the whitelist — a hallucinated tool name
resolves to nothing.

`TOOL_DOMAIN_DESCRIPTIONS`/`DOMAIN_EXEMPLARS`/`TOOL_EXEMPLARS` below are data,
not code: read from `data/tool_exemplars/<domain>.yaml` via `tools.exemplars`
(the `tools` counterpart of `prompts.loader`/`examples.loader`), one file per
domain covering its description plus every tool's example queries.
"""

from langchain_core.tools import BaseTool

from tool_names import ToolDomain
from tools.exemplars import ToolDomainExemplarSpec, all_domain_exemplars
from tools import chemistry as chemistry_domain
from tools import computer_science as computer_science_domain
from tools import datetime as datetime_domain
from tools import escalation as escalation_domain
from tools import finance as finance_domain
from tools import foreign_language as foreign_language_domain
from tools import geometry as geometry_domain
from tools import math as math_domain
from tools import measurement as measurement_domain
from tools import physics as physics_domain
from tools import quant as quant_domain
from tools import text as text_domain

# The domains that own raw tools, keyed by their catalog `domain_id` — the
# single source pairing a `ToolDomain` to the package whose `RAW_TOOLS` it
# scopes. Both the raw-tool registry and the Layer-2 catalog (`AiTool.
# domain_id`, populated by `tools.catalog.sync_tool_catalog`) are
# derived from this, so a new domain is added in exactly one place.
_CATALOG_DOMAINS: dict[ToolDomain, object] = {
    ToolDomain.MATH: math_domain,
    ToolDomain.TEXT: text_domain,
    ToolDomain.MEASUREMENT: measurement_domain,
    ToolDomain.QUANT: quant_domain,
    ToolDomain.DATETIME: datetime_domain,
    ToolDomain.PHYSICS: physics_domain,
    ToolDomain.CHEMISTRY: chemistry_domain,
    ToolDomain.GEOMETRY: geometry_domain,
    ToolDomain.FINANCE: finance_domain,
    ToolDomain.COMPUTER_SCIENCE: computer_science_domain,
    ToolDomain.FOREIGN_LANGUAGE: foreign_language_domain,
}

# `escalation_tools_agent` is the only remaining real "domain tool" — a
# bindable `BaseTool`, unconditionally bound by `ToolRouter` on every call.
DOMAIN_TOOLS: list[BaseTool] = [escalation_domain.DOMAIN_TOOL]

# Raw tools grouped by their catalog domain id, and the reverse lookup — both
# consumed by `tools.catalog` (to tag each catalog row with its
# `domain_id`) and by the Layer-2 retriever (to resolve retrieved names back
# to the catalog domain they belong to).
RAW_TOOLS_BY_DOMAIN: dict[ToolDomain, list[BaseTool]] = {
    domain: list(pkg.RAW_TOOLS) for domain, pkg in _CATALOG_DOMAINS.items()
}

TOOL_DOMAIN_OF: dict[str, ToolDomain] = {
    tool.name: domain for domain, tools in RAW_TOOLS_BY_DOMAIN.items() for tool in tools
}

_EXEMPLAR_SPECS: dict[ToolDomain, ToolDomainExemplarSpec] = {
    ToolDomain(spec.domain): spec for spec in all_domain_exemplars()
}

# One-line, router-facing summary of each domain's domain — the Layer-1
# taxonomy. Deliberately terser than the domain tools' own selection-prompt
# descriptions (which the master LLM sees): the router only needs to pick a
# domain, not decide exactly which tool to call. Sourced from
# `data/tool_exemplars/<domain>.yaml`'s `description` field.
TOOL_DOMAIN_DESCRIPTIONS: dict[ToolDomain, str] = {
    domain: spec.description for domain, spec in _EXEMPLAR_SPECS.items()
}

# Concrete example queries per domain — the Layer-1a retrieval index. A short/
# low-signal query ("2313 x 3333 = ?") matches these example *queries* far
# more strongly than it matches an abstract description, which is where
# description-only embedding routing failed (chemistry outranking math on a
# pure multiplication). `sync_tool_catalog` embeds each of these (plus the
# domain's `TOOL_DOMAIN_DESCRIPTIONS` text as an implicit exemplar) into
# `ai_tool_domain_exemplars`; retrieval ranks a domain by the MAX similarity
# across them. Keep them phrased the way a student actually asks, and cover
# the domain's breadth — this set is small and does not grow with tool count.
# Sourced from `data/tool_exemplars/<domain>.yaml`'s `domain_exemplars` field.
DOMAIN_EXEMPLARS: dict[ToolDomain, list[str]] = {
    domain: spec.domain_exemplars for domain, spec in _EXEMPLAR_SPECS.items()
}

# Per-tool example queries — the Layer-2 retrieval index, analogous to
# `DOMAIN_EXEMPLARS` but scoping *which tool within a domain*. A partial map:
# a tool absent here is still retrievable via its discovery text (name +
# description), embedded as an implicit exemplar by `sync_tool_catalog`, so
# an unenriched or newly added tool degrades to description-only matching
# rather than becoming invisible. Enrich a tool here (or, at scale, generate
# these) when two tools in one domain are easily confused. Sourced from every
# domain file's `tool_exemplars` field.
TOOL_EXEMPLARS: dict[str, list[str]] = {
    name: exemplars
    for spec in _EXEMPLAR_SPECS.values()
    for name, exemplars in spec.tool_exemplars.items()
}

_RAW_TOOLS: list[BaseTool] = [tool for tools in RAW_TOOLS_BY_DOMAIN.values() for tool in tools]

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (*_RAW_TOOLS, *DOMAIN_TOOLS)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = [
    "DOMAIN_EXEMPLARS",
    "DOMAIN_TOOLS",
    "RAW_TOOLS_BY_DOMAIN",
    "TOOL_EXEMPLARS",
    "TOOL_DOMAIN_DESCRIPTIONS",
    "TOOL_DOMAIN_OF",
    "TOOL_REGISTRY",
    "resolve_tools",
]
