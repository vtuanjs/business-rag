"""Reads the router's per-domain taxonomy text and exemplar queries from
`data/tool_exemplars/<domain>.yaml` — the `tools` counterpart of
`prompts.loader`/`examples.loader`, applied to the 2-layer tool router's
hand-authored data (`TOOL_DOMAIN_DESCRIPTIONS`, `DOMAIN_EXEMPLARS`,
`TOOL_EXEMPLARS`) instead of prompts or few-shot examples. One file per
domain — description, Layer-1a domain exemplars, and Layer-2 per-tool
exemplars for every tool in that domain all live together, since
`tools.catalog.sync_tool_catalog` already walks them per domain. Files are
the runtime source of truth, read once at import time by `tools/__init__.py`
and cached for process lifetime — editing a file takes effect on the next
restart (plus `just sync-tools` to push it into the embedded catalog).
"""

from pathlib import Path

import yaml
from pydantic import BaseModel

EXEMPLARS_DIR = Path(__file__).resolve().parents[2] / "data" / "tool_exemplars"


class ToolDomainExemplarSpec(BaseModel):
    domain: str
    description: str
    domain_exemplars: list[str] = []
    tool_exemplars: dict[str, list[str]] = {}


def _read_spec(path: Path) -> ToolDomainExemplarSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ToolDomainExemplarSpec.model_validate(data)


def all_domain_exemplars() -> list[ToolDomainExemplarSpec]:
    """Every domain's exemplar file, sorted by filename."""
    return [_read_spec(path) for path in sorted(EXEMPLARS_DIR.glob("*.yaml"))]
