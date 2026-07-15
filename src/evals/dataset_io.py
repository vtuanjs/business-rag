"""Parse/serialize `EvalCase` lists to/from admin-uploaded dataset files
(`POST /admin/datasets/import`, `GET /admin/datasets/{id}/export`) — the
`evals` counterpart of `evals.loader`, applied to an arbitrary uploaded file
instead of `data/evals/*.yaml`. Unlike the golden set, an imported dataset
has no filename-per-case convention, so every case must carry its own `id`
in the file. Three formats round-trip the same `EvalCase` field set; CSV is
the odd one out (`criteria`/`expected_tool_args` need a flat cell encoding).
"""

import csv
import io
import json
from enum import StrEnum

import yaml
from pydantic import ValidationError

from evals.case import EvalCase

CSV_CRITERIA_SEPARATOR = ";"


class DatasetFormat(StrEnum):
    YAML = "yaml"
    CSV = "csv"
    JSON = "json"


class DatasetParseError(ValueError):
    """Raised with every invalid row/entry collected, not just the first —
    so an admin fixing a bad file sees every problem in one pass."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _cases_from_dicts(raw_cases: list[dict]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    errors: list[str] = []
    for index, raw in enumerate(raw_cases):
        try:
            cases.append(EvalCase.model_validate(raw))
        except ValidationError as exc:
            errors.append(f"row {index}: {exc}")
    if errors:
        raise DatasetParseError(errors)
    return cases


def _parse_yaml(content: bytes) -> list[EvalCase]:
    data = yaml.safe_load(content.decode("utf-8"))
    if not isinstance(data, list):
        raise DatasetParseError(["file must be a YAML list of eval cases"])
    return _cases_from_dicts(data)


def _parse_json(content: bytes) -> list[EvalCase]:
    data = json.loads(content.decode("utf-8"))
    if not isinstance(data, list):
        raise DatasetParseError(["file must be a JSON array of eval cases"])
    return _cases_from_dicts(data)


def _csv_cell_to_case_dict(row: dict[str, str]) -> dict:
    raw: dict = {}
    for key, value in row.items():
        if value is None or value == "":
            continue
        if key == "criteria":
            raw[key] = [c.strip() for c in value.split(CSV_CRITERIA_SEPARATOR) if c.strip()]
        elif key == "expected_tool_args":
            try:
                raw[key] = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"expected_tool_args must be JSON: {exc}") from exc
        else:
            raw[key] = value
    return raw


def _parse_csv(content: bytes) -> list[EvalCase]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8")))
    raw_cases: list[dict] = []
    errors: list[str] = []
    for index, row in enumerate(reader):
        try:
            raw_cases.append(_csv_cell_to_case_dict(row))
        except ValueError as exc:
            errors.append(f"row {index}: {exc}")
    if errors:
        raise DatasetParseError(errors)
    return _cases_from_dicts(raw_cases)


def parse_dataset(content: bytes, fmt: DatasetFormat) -> list[EvalCase]:
    """Parse an uploaded dataset file into `EvalCase`s. Raises
    `DatasetParseError` listing every invalid row/entry."""
    if fmt is DatasetFormat.YAML:
        return _parse_yaml(content)
    if fmt is DatasetFormat.JSON:
        return _parse_json(content)
    return _parse_csv(content)


def _case_to_dict(case: EvalCase) -> dict:
    return case.model_dump(mode="json", exclude_none=True)


def _export_yaml(cases: list[EvalCase]) -> bytes:
    return yaml.safe_dump(
        [_case_to_dict(c) for c in cases], sort_keys=False, allow_unicode=True
    ).encode("utf-8")


def _export_json(cases: list[EvalCase]) -> bytes:
    return json.dumps([_case_to_dict(c) for c in cases], indent=2, ensure_ascii=False).encode(
        "utf-8"
    )


_CSV_FIELDS = [
    "id",
    "task",
    "question",
    "student_attempt",
    "grade",
    "school",
    "expected_answer",
    "expected_tool",
    "expected_tool_domain",
    "expected_tool_args",
    "criteria",
]


def _case_to_csv_row(case: EvalCase) -> dict[str, str]:
    data = _case_to_dict(case)
    row: dict[str, str] = {}
    for field in _CSV_FIELDS:
        value = data.get(field)
        if value is None:
            row[field] = ""
        elif field == "criteria":
            row[field] = CSV_CRITERIA_SEPARATOR.join(value)
        elif field == "expected_tool_args":
            row[field] = json.dumps(value)
        else:
            row[field] = str(value)
    return row


def _export_csv(cases: list[EvalCase]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for case in cases:
        writer.writerow(_case_to_csv_row(case))
    return buffer.getvalue().encode("utf-8")


def export_dataset(cases: list[EvalCase], fmt: DatasetFormat) -> bytes:
    """Serialize `EvalCase`s to the given format, inverse of `parse_dataset`."""
    if fmt is DatasetFormat.YAML:
        return _export_yaml(cases)
    if fmt is DatasetFormat.JSON:
        return _export_json(cases)
    return _export_csv(cases)
