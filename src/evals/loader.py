"""Reads golden-set eval cases from `data/evals/<case_id>.yaml` — the
`evals` counterpart of `prompts.loader`/`examples.loader`, applied to
`evals.case.EvalCase` instead of prompt text/few-shot examples. One file per
case, filename is the case's own `id` (validated to match), read via
`load_eval_cases()` into `evals.runner.GOLDEN_SET`. Files are the runtime
source of truth — `evals.catalog.sync_evals` mirrors them into Postgres for
`/admin` to browse/trigger runs, but nothing reads that table back into a
live eval run."""

from pathlib import Path

import yaml

from evals.case import EvalCase

EVALS_DIR = Path(__file__).resolve().parents[2] / "data" / "evals"


def _read_case(path: Path) -> EvalCase:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    case_id = data.get("id", path.stem)
    if case_id != path.stem:
        raise ValueError(
            f"eval case id {case_id!r} in {path} doesn't match its filename {path.stem!r}"
        )
    return EvalCase.model_validate({**data, "id": path.stem})


def load_eval_cases() -> list[EvalCase]:
    """Every case file under `data/evals/`, sorted by filename (case id)."""
    return [_read_case(path) for path in sorted(EVALS_DIR.glob("*.yaml"))]
