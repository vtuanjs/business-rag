"""Tests for evals.catalog — specifically that `case_row` stamps the
derived `case_type` (evals.runner.CaseType) onto the synced row."""

from evals.catalog import case_row
from evals.runner import CaseType, EvalCase
from task_type import TaskType


def _case(criteria: list[str]) -> EvalCase:
    return EvalCase(
        id="case-1",
        task=TaskType.HINT,
        question="Solve x^2 - 5x + 6 = 0",
        expected_answer="x = 2",
        criteria=criteria,
    )


def test_case_row_stamps_code_eval_for_all_code_criteria():
    row = case_row(_case(["answer_not_in_hints"]))
    assert row.case_type == CaseType.CODE_EVAL


def test_case_row_stamps_llm_eval_when_any_judge_criterion_present():
    row = case_row(_case(["answer_not_in_hints", "hints_progressive"]))
    assert row.case_type == CaseType.LLM_EVAL
