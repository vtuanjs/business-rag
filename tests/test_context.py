"""Tests for agents.context.TutorContext.student_level_description."""

from agents.context import TutorContext
from examples.school import SchoolLevel


def test_student_level_description_is_none_when_neither_set():
    assert TutorContext().student_level_description() is None


def test_student_level_description_with_grade_only():
    context = TutorContext(grade="8")
    assert context.student_level_description() == "Grade 8"


def test_student_level_description_with_school_only():
    context = TutorContext(school=SchoolLevel.MIDDLE)
    assert context.student_level_description() == "Middle School"


def test_student_level_description_with_both():
    context = TutorContext(grade="8", school=SchoolLevel.MIDDLE)
    assert context.student_level_description() == "Grade 8 (Middle School)"


def test_max_tokens_defaults_are_tuned_not_none():
    # Tuned 2026-07-12 from real `just eval` output — no longer the
    # uncapped-by-default placeholder these fields started as.
    context = TutorContext()
    assert context.chat_max_tokens == 2048
    assert context.hint_max_tokens == 768
    assert context.solution_max_tokens == 4096
    assert context.memory_max_tokens == 1024


def test_solution_max_tokens_clears_the_thinking_budget():
    # Anthropic rejects max_tokens <= thinking.budget_tokens, so the default
    # cap must leave real room above the default thinking budget, not just
    # equal or barely exceed it.
    context = TutorContext()
    assert context.solution_max_tokens > context.solution_thinking_budget_tokens
