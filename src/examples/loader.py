"""Reads curated few-shot examples from
`data/few_shot_examples/<domain>/<grade>/<key>.yaml` — the `examples`
counterpart of `prompts.loader`, applied to the few-shot example bank
instead of system prompts. One file per example (filename is its `key`),
grouped into per-domain, per-grade subdirectories purely for readability —
`examples.bank` flattens them back into one list, same as it always has.
The `<grade>` directory level doubles as authored metadata (like `<domain>`
one level up): a real grade value, or `any/` for an example that applies to
every grade. Files are the runtime source of truth; `examples.catalog`
mirrors them into Postgres+pgvector (table `few_shot_examples`) for
retrieval, but nothing here is read back from that table.
"""

from pathlib import Path

import yaml

from examples.common import ExampleSpec
from examples.grades import GRADES
from tool_names import ToolDomain

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "few_shot_examples"

# The grade-directory name for an example with no specific grade — stamped
# as `ExampleSpec.grade = None` (a generic example matches every grade
# filter at retrieval time), not the literal string "any".
ANY_GRADE_DIR = "any"


def _grade_from_dir(name: str) -> str | None:
    if name == ANY_GRADE_DIR:
        return None
    if name not in GRADES:
        raise ValueError(
            f"Unknown grade directory {name!r} under {EXAMPLES_DIR} — add it to "
            "examples.grades.GRADES or file the example under 'any/' instead"
        )
    return name


def _read_spec(path: Path, domain: ToolDomain, grade: str | None) -> ExampleSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExampleSpec.model_validate({**data, "domain": domain, "grade": grade})


def load_examples(domain: str) -> list[ExampleSpec]:
    """Every example file under `data/few_shot_examples/<domain>/<grade>/`,
    sorted by grade-directory name then filename, each stamped with
    `domain` and `grade` (the two directories it was read from). Returns an
    empty list for a domain with no curated examples yet (no directory
    required)."""
    domain_dir = EXAMPLES_DIR / domain
    if not domain_dir.is_dir():
        return []
    tool_domain = ToolDomain(domain)
    specs = []
    for grade_dir in sorted(p for p in domain_dir.iterdir() if p.is_dir()):
        grade = _grade_from_dir(grade_dir.name)
        specs.extend(
            _read_spec(path, tool_domain, grade) for path in sorted(grade_dir.glob("*.yaml"))
        )
    return specs


def all_examples() -> list[ExampleSpec]:
    """Every example file across every domain/grade, for `examples.catalog.
    sync_examples` to mirror."""
    specs = []
    for path in sorted(EXAMPLES_DIR.glob("*/*/*.yaml")):
        domain = ToolDomain(path.parent.parent.name)
        grade = _grade_from_dir(path.parent.name)
        specs.append(_read_spec(path, domain, grade))
    return specs
