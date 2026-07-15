"""Keeps the DB criteria catalog (`storages.postgres.SyncedCriterion`) in
sync with the in-code criteria vocabulary (`evals.runner.Criterion` plus
its `JUDGE_RUBRICS`/`CODE_CRITERION_DESCRIPTIONS`/`CRITERION_THRESHOLDS`
dicts) — the same shape as `prompts.catalog.sync_prompts`, applied to eval
criteria instead of prompt text.

Why this exists: a criterion only actually scores through
`CODE_CRITERIA`/`JUDGE_RUBRICS` in code — this catalog is never read back
into a live run. But `/admin`'s case detail view needs to explain what a
criterion name (e.g. `tool_was_called`) means and what it's scored against
without importing Python. `sync_criteria` upserts one `SyncedCriterion` row
per `Criterion` member, keyed by a content hash so an unchanged deploy does
no DB writes, and prunes rows for criteria removed from the enum.
"""

import argparse
import asyncio
import hashlib
import json
import logging

from pydantic import BaseModel

from evals.runner import (
    CRITERION_THRESHOLDS,
    CaseType,
    Criterion,
    JUDGE_RUBRICS,
    criterion_description,
)
from storages.postgres.models import SyncedCriterion
from storages.providers import get_criteria_catalog_store

logger = logging.getLogger(__name__)


class CriteriaSyncResult(BaseModel):
    """Outcome of a catalog sync: how many criteria were (re-)upserted, how
    many were left untouched because their content hash matched what's
    stored, and how many stale rows (criteria removed from the enum) were
    pruned."""

    upserted: int
    skipped: int
    pruned: int


def _hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _case_type(criterion: Criterion) -> CaseType:
    return CaseType.LLM_EVAL if criterion in JUDGE_RUBRICS else CaseType.CODE_EVAL


def criterion_content_hash(criterion: Criterion) -> str:
    """A stable digest of everything a sync would write for one criterion —
    stamped on `SyncedCriterion.content_hash` so an unchanged criterion
    does no rewrite."""
    return _hash(
        {
            "case_type": _case_type(criterion).value,
            "description": criterion_description(criterion),
            "threshold": CRITERION_THRESHOLDS.get(criterion),
        }
    )


async def sync_criteria(*, force: bool = False) -> CriteriaSyncResult:
    """Upsert one `SyncedCriterion` row per `evals.runner.Criterion` member,
    then prune rows whose id is no longer among them. Skips are per-row:
    unchanged content hash -> no write. `force=True` rewrites every row
    regardless (pruning of removed criteria still runs either way)."""
    keep_ids: list[str] = []
    upserted = 0
    skipped = 0
    async with get_criteria_catalog_store() as store:
        stored = {} if force else await store.get_content_hashes()
        for criterion in Criterion:
            keep_ids.append(criterion.value)
            content_hash = criterion_content_hash(criterion)
            if stored.get(criterion.value) == content_hash:
                skipped += 1
                continue
            await store.upsert_criterion(
                SyncedCriterion(
                    id=criterion.value,
                    case_type=_case_type(criterion).value,
                    description=criterion_description(criterion) or "",
                    threshold=CRITERION_THRESHOLDS.get(criterion),
                    content_hash=content_hash,
                )
            )
            upserted += 1
        pruned = await store.prune(keep_ids)
    return CriteriaSyncResult(upserted=upserted, skipped=skipped, pruned=pruned)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Rebuild the DB criteria catalog from evals.runner.Criterion."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rewrite every criterion even if its content hash is unchanged.",
    )
    args = parser.parse_args()
    result = asyncio.run(sync_criteria(force=args.force))
    logger.info(
        "criteria catalog synced: %d upserted, %d skipped, %d pruned",
        result.upserted,
        result.skipped,
        result.pruned,
    )
