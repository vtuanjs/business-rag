"""Unit tests for `evals.dataset_io` — format-agnostic parse/export of
`EvalCase` lists to/from admin-uploaded dataset files."""

import pytest

from evals.case import EvalCase
from evals.dataset_io import DatasetFormat, DatasetParseError, export_dataset, parse_dataset


def _case(**overrides) -> EvalCase:
    defaults = dict(
        id="case-1",
        task="hint",
        question="What is 2 + 2?",
        expected_answer="4",
        criteria=["answer_not_in_hints"],
    )
    defaults.update(overrides)
    return EvalCase.model_validate(defaults)


@pytest.mark.parametrize("fmt", [DatasetFormat.YAML, DatasetFormat.JSON, DatasetFormat.CSV])
def test_round_trip_preserves_core_fields(fmt):
    cases = [_case(), _case(id="case-2", task="solution", criteria=["final_answer_correct"])]
    content = export_dataset(cases, fmt)
    parsed = parse_dataset(content, fmt)
    assert [c.id for c in parsed] == ["case-1", "case-2"]
    assert [c.question for c in parsed] == [c.question for c in cases]
    assert [c.criteria for c in parsed] == [c.criteria for c in cases]


@pytest.mark.parametrize("fmt", [DatasetFormat.YAML, DatasetFormat.JSON, DatasetFormat.CSV])
def test_round_trip_preserves_optional_fields(fmt):
    case = _case(
        student_attempt="I tried 3",
        grade="8",
        school="middle",
        expected_tool="add",
        expected_tool_args={"a": 1, "b": 2},
    )
    parsed = parse_dataset(export_dataset([case], fmt), fmt)[0]
    assert parsed.student_attempt == "I tried 3"
    assert parsed.grade == "8"
    assert parsed.school.value == "middle"
    assert parsed.expected_tool == "add"
    assert parsed.expected_tool_args == {"a": 1, "b": 2}


def test_parse_yaml_requires_list():
    with pytest.raises(DatasetParseError):
        parse_dataset(b"id: case-1\n", DatasetFormat.YAML)


def test_parse_collects_every_invalid_row():
    bad = "- id: case-1\n  task: hint\n  question: no criteria\n- id: case-2\n  task: hint\n  question: also no criteria\n"
    with pytest.raises(DatasetParseError) as exc_info:
        parse_dataset(bad.encode("utf-8"), DatasetFormat.YAML)
    assert len(exc_info.value.errors) == 2


def test_parse_csv_criteria_semicolon_split():
    csv_content = (
        "id,task,question,expected_answer,criteria\n"
        'c1,hint,"2+2?",4,answer_not_in_hints;hints_progressive\n'
    )
    cases = parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
    assert cases[0].criteria == ["answer_not_in_hints", "hints_progressive"]


def test_parse_csv_empty_optional_cells_become_none():
    csv_content = "id,task,question,expected_answer,criteria\nc1,hint,q,,answer_not_in_hints\n"
    cases = parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
    assert cases[0].expected_answer is None


def test_parse_csv_bad_tool_args_json_is_a_row_error():
    csv_content = (
        "id,task,question,criteria,expected_tool_args\n"
        "c1,hint,q,answer_not_in_hints,{not valid json}\n"
    )
    with pytest.raises(DatasetParseError):
        parse_dataset(csv_content.encode("utf-8"), DatasetFormat.CSV)
