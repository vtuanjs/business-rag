"""Keeps the DB eval catalog (`storages.postgres.EvalSuite`/`EvalCaseRow`) in
sync with the golden set (`evals.runner.GOLDEN_SET`, sourced from
`data/evals/*.yaml` via `evals.loader`) — the same shape as
`tools.catalog.sync_tool_catalog`/`examples.catalog.sync_examples`, applied
to eval cases instead of tool selection/few-shot examples.

Why this exists: the golden set's YAML files are source-owned (code review
is where "what is a correct answer" gets decided — `docs/tracing-in-admin.
md`), but an admin triggering a run from `/admin` needs to see the suite
exists and pick cases without reading the files directly. `sync_evals`
upserts one `EvalSuite` row (named "golden-set") plus one `EvalCaseRow` per
`GOLDEN_SET` entry, keyed by a content hash so an unchanged deploy does no
DB writes. Unlike the tool catalog/example bank, there's no embedding step —
eval cases aren't retrieved by similarity, just listed — so this needs
Postgres reachable but not the embedding model, and skips are decided at the
whole-suite level (`storages.postgres.PostgresEvalCatalogStore.upsert_suite`'s
own contract: a suite whose `content_hash` is unchanged is left untouched;
otherwise every case row is replaced, not diffed one at a time).
"""

import argparse
import asyncio
import hashlib
import json
import logging

from pydantic import BaseModel

from evals.runner import GOLDEN_SET, EvalCase, case_type
from examples.school import SchoolLevel
from task_type import TaskType
from tool_names import ToolDomain
from pkg.utils import naive_utcnow, uuid7
from storages.postgres.models import EvalCaseRow, EvalSuite
from storages.providers import get_eval_catalog_store

logger = logging.getLogger(__name__)

GOLDEN_SET_SUITE_NAME = "golden-set"


class EvalSyncResult(BaseModel):
    """Outcome of a catalog sync: whether the suite was (re-)written (its
    content hash changed since the last sync) and how many cases it now
    contains."""

    suite_name: str
    upserted: bool
    case_count: int


def _hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def case_content_hash(case: EvalCase) -> str:
    """A stable digest of everything a sync would write for one case —
    stamped on `EvalCaseRow.content_hash` for future finer-grained diffing,
    even though today's `upsert_suite` only compares hashes at the whole-
    suite level (see module docstring)."""
    return _hash(case.model_dump(mode="json"))


def suite_content_hash(cases: list[EvalCase]) -> str:
    """A stable digest of the whole golden set — changes whenever any case
    is added, removed, or edited, driving `upsert_suite`'s skip-if-unchanged
    contract."""
    return _hash([case_content_hash(case) for case in cases])


def case_row(case: EvalCase) -> EvalCaseRow:
    return EvalCaseRow(
        id=uuid7(),
        suite_id="",  # set by PostgresEvalCatalogStore.upsert_suite before insert
        case_id=case.id,
        task=case.task.value,
        question=case.question,
        student_attempt=case.student_attempt,
        grade=case.grade,
        school=case.school.value if case.school else None,
        expected_answer=case.expected_answer,
        expected_tool=case.expected_tool,
        expected_tool_domain=case.expected_tool_domain.value if case.expected_tool_domain else None,
        expected_tool_args=case.expected_tool_args,
        criteria=list(case.criteria),
        case_type=case_type(case).value,
        content_hash=case_content_hash(case),
    )


def case_from_row(row: EvalCaseRow) -> EvalCase:
    """Inverse of `case_row` — reconstructs a runnable `EvalCase` from a
    synced `EvalCaseRow`, used by `api.admin`'s admin-triggered run
    (`POST /admin/evals/runs`) and dataset export (`GET /admin/datasets/
    {suite_id}/export`) to turn a suite's stored cases back into an
    `EvalCase`."""
    return EvalCase(
        id=row.case_id,
        task=TaskType(row.task),
        question=row.question,
        student_attempt=row.student_attempt,
        grade=row.grade,
        school=SchoolLevel(row.school) if row.school else None,
        expected_answer=row.expected_answer,
        expected_tool=row.expected_tool,
        expected_tool_domain=ToolDomain(row.expected_tool_domain)
        if row.expected_tool_domain
        else None,
        expected_tool_args=row.expected_tool_args,
        criteria=list(row.criteria),
    )


async def sync_evals(cases: list[EvalCase] = GOLDEN_SET, *, force: bool = False) -> EvalSyncResult:
    """Upsert `GOLDEN_SET` as one named suite. `force=True` bypasses the
    content-hash skip and rewrites the suite unconditionally (e.g. after a
    manual DB edit that needs overwriting)."""
    content_hash = suite_content_hash(cases) if not force else f"force:{uuid7()}"
    suite = EvalSuite(
        id=uuid7(),
        name=GOLDEN_SET_SUITE_NAME,
        description="The curated golden set (data/evals/*.yaml, evals.runner.GOLDEN_SET).",
        content_hash=content_hash,
        synced_at=naive_utcnow(),
    )
    case_rows = [case_row(case) for case in cases]
    async with get_eval_catalog_store() as store:
        existing = next(
            (s for s in await store.list_suites() if s.name == GOLDEN_SET_SUITE_NAME), None
        )
        upserted = force or existing is None or existing.content_hash != content_hash
        await store.upsert_suite(suite, case_rows)
    return EvalSyncResult(
        suite_name=GOLDEN_SET_SUITE_NAME, upserted=upserted, case_count=len(case_rows)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Rebuild the DB eval catalog from GOLDEN_SET.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rewrite the suite even if its content hash is unchanged.",
    )
    args = parser.parse_args()
    result = asyncio.run(sync_evals(force=args.force))
    if result.upserted:
        logger.info("eval catalog synced: %r (%d cases)", result.suite_name, result.case_count)
    else:
        logger.info("eval catalog unchanged: %r (%d cases)", result.suite_name, result.case_count)
