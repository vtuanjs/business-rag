"""Canonical, ordered grade levels the few-shot example bank filters on.

A single ordered chain, not a bare int per example: inserting a new level
(e.g. a "kindergarten" grade before "1") or renaming a label means editing
this one list, not touching every YAML file that already carries a grade.
`grade_rank` is what actually gets stored/compared (`FewShotExample.grade`,
`FewShotExampleStore.retrieve`'s `grade` param) — the label's *position* in
`GRADES`, so storage/retrieval work with a small, densely-ordered int while
callers keep authoring/passing the human label ("9").

Reordering or inserting into `GRADES` changes every existing example's
rank without changing its authored label, so it won't be picked up by
`sync_examples`'s per-row content-hash skip — run `just sync-examples
--force` after any change here.
"""

GRADES: tuple[str, ...] = tuple(str(n) for n in range(1, 14))


def grade_rank(grade: str) -> int:
    """Position of `grade` in `GRADES` — raises `ValueError` for a label
    not in the chain, same fail-fast shape as `ToolDomain(value)`."""
    return GRADES.index(grade)
