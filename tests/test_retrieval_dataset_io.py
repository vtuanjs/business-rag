"""Round-trip + error handling for the retrieval dataset import/export
(`evals.retrieval_dataset_io`), mirroring `tests/test_evals_dataset_io.py`.
Pure parsing — no DB, models, or network."""

import pytest

from evals.dataset_io import DatasetFormat, DatasetParseError
from evals.retrieval import RetrievalEvalCase
from evals.retrieval_dataset_io import export_retrieval_dataset, parse_retrieval_dataset

_CASES = [
    RetrievalEvalCase(id="c1", query="what is the refund policy?", relevant_chunk_ids=["a", "b"]),
    RetrievalEvalCase(id="c2", query="unlabelled one", relevant_chunk_ids=[]),
]


@pytest.mark.parametrize("fmt", [DatasetFormat.YAML, DatasetFormat.JSON, DatasetFormat.CSV])
def test_round_trip(fmt):
    parsed = parse_retrieval_dataset(export_retrieval_dataset(_CASES, fmt), fmt)
    assert [c.id for c in parsed] == ["c1", "c2"]
    assert parsed[0].query == "what is the refund policy?"
    assert parsed[0].relevant_chunk_ids == ["a", "b"]
    # An unlabelled case survives the trip (it's skipped at scoring, not import).
    assert parsed[1].relevant_chunk_ids == []


def test_parse_yaml_list_of_cases():
    content = b"""
- id: c1
  query: q1
  relevant_chunk_ids: [x, y]
"""
    cases = parse_retrieval_dataset(content, DatasetFormat.YAML)
    assert cases[0].relevant_chunk_ids == ["x", "y"]


def test_parse_csv_splits_chunk_ids_on_semicolon():
    content = b"id,query,relevant_chunk_ids\nc1,q1,x;y;z\n"
    cases = parse_retrieval_dataset(content, DatasetFormat.CSV)
    assert cases[0].relevant_chunk_ids == ["x", "y", "z"]


def test_non_list_yaml_rejected():
    with pytest.raises(DatasetParseError):
        parse_retrieval_dataset(b"id: c1", DatasetFormat.YAML)


def test_non_list_json_rejected():
    with pytest.raises(DatasetParseError):
        parse_retrieval_dataset(b'{"id": "c1"}', DatasetFormat.JSON)


def test_every_invalid_row_is_reported_not_just_the_first():
    # Both rows are missing the required `query`.
    content = b'[{"id": "c1"}, {"id": "c2"}]'
    with pytest.raises(DatasetParseError) as exc:
        parse_retrieval_dataset(content, DatasetFormat.JSON)
    assert len(exc.value.errors) == 2
    assert "row 0" in exc.value.errors[0]
    assert "row 1" in exc.value.errors[1]
