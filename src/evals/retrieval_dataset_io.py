"""Parse/serialize `RetrievalEvalCase` lists to/from admin-uploaded dataset
files (`POST /admin/retrieval-datasets/import`, `GET /admin/retrieval-datasets/
{id}/export`) — the retrieval counterpart of `evals.dataset_io`, applied to a
labelled query→relevant-chunk set instead of answer-quality cases.

`DatasetFormat`/`DatasetParseError` are reused from `evals.dataset_io` rather
than redefined: an admin uploading either kind of dataset picks from the same
format vocabulary and expects the same all-errors-at-once failure. CSV is the
odd format out — `relevant_chunk_ids` needs a flat cell encoding.
"""

import csv
import io
import json

import yaml
from pydantic import ValidationError

from evals.dataset_io import DatasetFormat, DatasetParseError
from evals.retrieval import RetrievalEvalCase

CSV_CHUNK_ID_SEPARATOR = ";"

_CSV_FIELDS = ["id", "query", "relevant_chunk_ids"]


def _cases_from_dicts(raw_cases: list[dict]) -> list[RetrievalEvalCase]:
    cases: list[RetrievalEvalCase] = []
    errors: list[str] = []
    for index, raw in enumerate(raw_cases):
        try:
            cases.append(RetrievalEvalCase.model_validate(raw))
        except ValidationError as exc:
            errors.append(f"row {index}: {exc}")
    if errors:
        raise DatasetParseError(errors)
    return cases


def _parse_yaml(content: bytes) -> list[RetrievalEvalCase]:
    data = yaml.safe_load(content.decode("utf-8"))
    if not isinstance(data, list):
        raise DatasetParseError(["file must be a YAML list of retrieval eval cases"])
    return _cases_from_dicts(data)


def _parse_json(content: bytes) -> list[RetrievalEvalCase]:
    data = json.loads(content.decode("utf-8"))
    if not isinstance(data, list):
        raise DatasetParseError(["file must be a JSON array of retrieval eval cases"])
    return _cases_from_dicts(data)


def _csv_row_to_case_dict(row: dict[str, str]) -> dict:
    raw: dict = {}
    for key, value in row.items():
        if value is None or value == "":
            continue
        if key == "relevant_chunk_ids":
            raw[key] = [c.strip() for c in value.split(CSV_CHUNK_ID_SEPARATOR) if c.strip()]
        else:
            raw[key] = value
    return raw


def _parse_csv(content: bytes) -> list[RetrievalEvalCase]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8")))
    return _cases_from_dicts([_csv_row_to_case_dict(row) for row in reader])


def parse_retrieval_dataset(content: bytes, fmt: DatasetFormat) -> list[RetrievalEvalCase]:
    """Parse an uploaded labelled retrieval set into `RetrievalEvalCase`s.
    Raises `DatasetParseError` listing every invalid row/entry."""
    if fmt is DatasetFormat.YAML:
        return _parse_yaml(content)
    if fmt is DatasetFormat.JSON:
        return _parse_json(content)
    return _parse_csv(content)


def _case_to_dict(case: RetrievalEvalCase) -> dict:
    return case.model_dump(mode="json")


def _export_yaml(cases: list[RetrievalEvalCase]) -> bytes:
    return yaml.safe_dump(
        [_case_to_dict(c) for c in cases], sort_keys=False, allow_unicode=True
    ).encode("utf-8")


def _export_json(cases: list[RetrievalEvalCase]) -> bytes:
    return json.dumps([_case_to_dict(c) for c in cases], indent=2, ensure_ascii=False).encode(
        "utf-8"
    )


def _export_csv(cases: list[RetrievalEvalCase]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for case in cases:
        writer.writerow(
            {
                "id": case.id,
                "query": case.query,
                "relevant_chunk_ids": CSV_CHUNK_ID_SEPARATOR.join(case.relevant_chunk_ids),
            }
        )
    return buffer.getvalue().encode("utf-8")


def export_retrieval_dataset(cases: list[RetrievalEvalCase], fmt: DatasetFormat) -> bytes:
    """Serialize `RetrievalEvalCase`s, inverse of `parse_retrieval_dataset`."""
    if fmt is DatasetFormat.YAML:
        return _export_yaml(cases)
    if fmt is DatasetFormat.JSON:
        return _export_json(cases)
    return _export_csv(cases)
