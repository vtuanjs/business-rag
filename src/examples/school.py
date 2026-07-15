"""Canonical school levels the few-shot example bank filters on — the
`school` counterpart of `examples.grades.GRADES`. Unlike grade, school
levels have no meaningful order (a high-school example isn't "more
advanced" than a middle-school one along a single axis) — this is a plain
`StrEnum` for validation, not an ordered chain. `ExampleRetriever.retrieve`
treats `school` as an exact-or-null filter, never a ceiling like grade.
"""

from enum import StrEnum


class SchoolLevel(StrEnum):
    ELEMENTARY = "elementary"
    MIDDLE = "middle"
    HIGH = "high"


# Human-readable form for prompt text (agents.context.TutorContext.
# student_level_description) and anywhere else a label beats the raw value.
SCHOOL_LEVEL_LABELS: dict[SchoolLevel, str] = {
    SchoolLevel.ELEMENTARY: "Elementary School",
    SchoolLevel.MIDDLE: "Middle School",
    SchoolLevel.HIGH: "High School",
}
