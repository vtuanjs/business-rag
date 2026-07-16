"""Unit tests for `evals.dataset_io` — format-agnostic parse/export of
`EvalCase` lists to/from admin-uploaded dataset files."""

import pytest

from evals.case import EvalCase
from evals.dataset_io import DatasetFormat, DatasetParseError, export_dataset, parse_dataset


def _case(**overrides) -> EvalCase:
    defaults = dict(
        id="case-1",
        task="chat",
        question="What does our refund policy say?",
        expected_answer="30 days",
        criteria=["answer_correct"],
    )
    defaults.update(overrides)
    return EvalCase.model_validate(defaults)


@pytest.mark.parametrize("fmt", [DatasetFormat.YAML, DatasetFormat.JSON, DatasetFormat.CSV])
def test_round_trip_preserves_core_fields(fmt):
    cases = [_case(), _case(id="case-2", criteria=["cites_source"])]
    content = export_dataset(cases, fmt)
    parsed = parse_dataset(content, fmt)
    assert [c.id for c in parsed] == ["case-1", "case-2"]
    assert [c.question for c in parsed] == [c.question for c in cases]
    assert [c.criteria for c in parsed] == [c.criteria for c in cases]


@pytest.mark.parametrize("fmt", [DatasetFormat.YAML, DatasetFormat.JSON, DatasetFormat.CSV])
def test_round_trip_preserves_optional_fields(fmt):
    case = _case(
        expected_tool="search_documents",
        expected_tool_args={"query": "refund policy"},
    )
    parsed = parse_dataset(export_dataset([case], fmt), fmt)[0]
    assert parsed.expected_tool == "search_documents"
    assert parsed.expected_tool_args == {"query": "refund policy"}


def test_parse_yaml_requires_list():
    with pytest.raises(DatasetParseError):
        parse_dataset(b"id: case-1\n", DatasetFormat.YAML)


def test_parse_collects_every_invalid_row():
    bad = (
        "- id: case-1\n  task: chat\n  question: no criteria\n"
        "- id: case-2\n  task: chat\n  question: also no criteria\n"
    )
    with pytest.raises(DatasetParseError) as exc_info:
        parse_dataset(bad.encode("utf-8"), DatasetFormat.YAML)
    assert len(exc_info.value.errors) == 2


def test_parse_csv_criteria_semicolon_split():
    csv_content = (
        "id,task,question,expected_answer,criteria\n"
        'c1,chat,"What is our refund policy?",30 days,answer_correct;cites_source\n'
    )
    cases = parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
    assert cases[0].criteria == ["answer_correct", "cites_source"]


def test_parse_csv_empty_optional_cells_become_none():
    csv_content = "id,task,question,expected_answer,criteria\nc1,chat,q,,answer_correct\n"
    cases = parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
    assert cases[0].expected_answer is None


def test_parse_csv_bad_tool_args_json_is_a_row_error():
    csv_content = (
        "id,task,question,criteria,expected_tool_args\nc1,chat,q,answer_correct,{not valid json}\n"
    )
    with pytest.raises(DatasetParseError):
        parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
