"""Reads system prompts from `data/prompts/*.yaml` — this is now where
prompt *text* lives, replacing hardcoded `DEFAULT_*_PROMPT` string literals
in `modules/*.py`/`agents/context.py`. Each module still exposes a
`DEFAULT_*_PROMPT` constant (so every other call site is unchanged); the
constant's value is just `load_prompt(name).prompt` now instead of an
inline string. Files are the runtime source of truth — `prompts.catalog`
mirrors them into Postgres for a future admin dashboard to browse, but
nothing reads that table back into a running call.
"""

import functools
from pathlib import Path

import yaml
from pydantic import BaseModel

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "data" / "prompts"


class PromptSpec(BaseModel):
    name: str
    description: str
    prompt: str


def _read_spec(path: Path) -> PromptSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PromptSpec.model_validate(data)


@functools.lru_cache(maxsize=None)
def load_prompt(name: str) -> PromptSpec:
    """Loads and caches one prompt by file stem (e.g. `"hint"` ->
    `data/prompts/hint.yaml`). Cached for process lifetime — like the
    string constants it replaces, a prompt edit takes effect on restart,
    not live."""
    return _read_spec(PROMPTS_DIR / f"{name}.yaml")


def all_prompts() -> list[PromptSpec]:
    """Every prompt file, for `prompts.catalog.sync_prompts` to mirror."""
    return [_read_spec(path) for path in sorted(PROMPTS_DIR.glob("*.yaml"))]
