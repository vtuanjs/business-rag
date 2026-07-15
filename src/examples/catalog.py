"""Keeps the few-shot example bank (`storages.postgres.FewShotExample`) in
sync with the in-code curated examples (`examples.bank.EXAMPLES`) —
the same shape as `tools.catalog.sync_tool_catalog` for the 2-layer
tool router's catalogs, applied to few-shot examples instead of tool
selection.

Why this exists: retrieval ranks over `FewShotExample.embedding`, but the
curated `(question, hint_output, solution_output)` content lives in code
(`examples.bank.EXAMPLES`) — a Pydantic object can't be persisted
directly and needs embedding before it's searchable. `sync_examples` walks
every `ExampleSpec`, upserts its row (embedding `question`), and prunes rows
whose key is no longer in the bank. Run it via `just sync-examples` (or
`python -m examples.catalog`) after adding/editing an example — it
needs the embedding model (`ai_gateway.embeddings.embed_text`) and Postgres
reachable, so it's an ops step, never part of the request path or the
offline test suite.

Embedding is best-effort per row: an example is still stored with a `None`
embedding when the model is unavailable, so a later sync (once embeddings
work) fills it in — the retriever simply treats it as unranked until then
(`PostgresFewShotExampleStore.retrieve` skips null-embedding rows).
"""

import argparse
import asyncio
import hashlib
import json
import logging
import sys

from pydantic import BaseModel

from ai_gateway.embeddings import embed_text, prewarm_embeddings
from examples.bank import EXAMPLES, ExampleSpec
from storages.providers import get_few_shot_example_store

logger = logging.getLogger(__name__)


class ExampleSyncResult(BaseModel):
    """Outcome of a bank sync: how many examples were (re-)upserted (and got
    a real, non-`None` embedding), how many were left untouched because their
    in-code content hash matched what's stored, and how many stale rows
    (removed from the bank) were pruned."""

    upserted: int
    embedded: int
    skipped: int
    pruned: int


def _hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def example_content_hash(example: ExampleSpec) -> str:
    """A stable digest of everything a sync would write and embed for one
    example — its question, domain/grade/school metadata, and both output
    payloads. `sync_examples` compares this against the stored
    `FewShotExample.content_hash` and leaves an example untouched when its
    in-code content is byte-for-byte unchanged since its last sync,
    independently of its sibling examples. Metadata is included so moving an
    example to a different domain directory (or editing its grade/school)
    re-syncs it even though `question`/outputs didn't change."""
    return _hash(
        {
            "question": example.question,
            "domain": example.domain.value if example.domain else None,
            "grade": example.grade,
            "school": example.school,
            "hint_output": example.hint_output.model_dump() if example.hint_output else None,
            "solution_output": (
                example.solution_output.model_dump() if example.solution_output else None
            ),
        }
    )


async def sync_examples(embed=embed_text, *, force: bool = False) -> ExampleSyncResult:
    """Upsert one `FewShotExample` row per `ExampleSpec` in
    `examples.bank.EXAMPLES`, then prune rows whose key is no longer
    in the bank. `embed` is injectable so tests can supply a deterministic
    stub instead of calling a real embedding model.

    Skips are per-row: an example whose stored `content_hash` matches its
    current in-code `example_content_hash` is **skipped** — no re-embedding —
    so an unchanged deploy does no embedding work. `force=True` rebuilds
    every row regardless (pruning of removed examples still runs either
    way)."""
    keep_keys: list[str] = []
    upserted = 0
    skipped = 0
    embedded = 0
    async with get_few_shot_example_store() as store:
        stored = {} if force else await store.get_content_hashes()
        for example in EXAMPLES:
            keep_keys.append(example.key)
            content_hash = example_content_hash(example)
            if stored.get(example.key) == content_hash:
                skipped += 1
                continue
            embedding = await embed(example.question)
            if embedding is not None:
                embedded += 1
            await store.upsert(
                key=example.key,
                question=example.question,
                hint_output=example.hint_output.model_dump() if example.hint_output else None,
                solution_output=(
                    example.solution_output.model_dump() if example.solution_output else None
                ),
                embedding=embedding,
                content_hash=content_hash,
                domain_id=example.domain.value if example.domain else None,
                grade=example.grade,
                school=example.school,
            )
            upserted += 1
        pruned = await store.prune(keep_keys)
    return ExampleSyncResult(upserted=upserted, embedded=embedded, skipped=skipped, pruned=pruned)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Rebuild the few-shot example bank from code.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild every example even if its content hash is unchanged (otherwise "
        "unchanged examples are skipped).",
    )
    args = parser.parse_args()
    # Same fail-fast rationale as tools.catalog: a systemically
    # unavailable embedding model would otherwise silently write every row
    # with a null embedding and report success.
    if not asyncio.run(prewarm_embeddings()):
        logger.error(
            "embedding model unavailable — install the 'huggingface' extra "
            "(`uv sync --extra huggingface`) before running sync-examples, or every "
            "example will be written with a null embedding"
        )
        sys.exit(1)
    result = asyncio.run(sync_examples(force=args.force))
    logger.info(
        "example bank synced: %d upserted (%d embedded), %d skipped, %d pruned",
        result.upserted,
        result.embedded,
        result.skipped,
        result.pruned,
    )
