"""Keeps the DB prompt catalog (`storages.postgres.SyncedPrompt`) in sync
with the in-code prompt files (`data/prompts/*.yaml`, read via
`prompts.loader.all_prompts`) — the same shape as `examples.catalog.
sync_examples`/`tools.catalog.sync_tool_catalog`, minus the embedding step
(prompts aren't retrieved by similarity, just listed).

Why this exists: the YAML files stay the runtime source of truth (see
`loader.py`) — nothing here is read back into a live call — but a future
admin dashboard needs to see the current prompt catalog without importing
Python. `sync_prompts` upserts one `SyncedPrompt` row per prompt file, keyed
by a content hash so an unchanged deploy does no DB writes, and prunes rows
for prompt files that were removed.
"""

import argparse
import asyncio
import hashlib
import json
import logging

from pydantic import BaseModel

from prompts.loader import PromptSpec, all_prompts
from storages.postgres.models import SyncedPrompt
from storages.providers import get_prompt_catalog_store

logger = logging.getLogger(__name__)


class PromptSyncResult(BaseModel):
    """Outcome of a catalog sync: how many prompts were (re-)upserted, how
    many were left untouched because their content hash matched what's
    stored, and how many stale rows (removed prompt files) were pruned."""

    upserted: int
    skipped: int
    pruned: int


def _hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def prompt_content_hash(spec: PromptSpec) -> str:
    """A stable digest of everything a sync would write for one prompt —
    stamped on `SyncedPrompt.content_hash` so an unchanged file does no
    rewrite."""
    return _hash({"description": spec.description, "prompt": spec.prompt})


async def sync_prompts(
    prompts: list[PromptSpec] | None = None, *, force: bool = False
) -> PromptSyncResult:
    """Upsert one `SyncedPrompt` row per `data/prompts/*.yaml` file, then
    prune rows whose name is no longer among them. Skips are per-row:
    unchanged content hash -> no write. `force=True` rewrites every row
    regardless (pruning of removed prompts still runs either way)."""
    specs = prompts if prompts is not None else all_prompts()
    keep_names: list[str] = []
    upserted = 0
    skipped = 0
    async with get_prompt_catalog_store() as store:
        stored = {} if force else await store.get_content_hashes()
        for spec in specs:
            keep_names.append(spec.name)
            content_hash = prompt_content_hash(spec)
            if stored.get(spec.name) == content_hash:
                skipped += 1
                continue
            await store.upsert_prompt(
                SyncedPrompt(
                    name=spec.name,
                    description=spec.description,
                    prompt=spec.prompt,
                    content_hash=content_hash,
                )
            )
            upserted += 1
        pruned = await store.prune(keep_names)
    return PromptSyncResult(upserted=upserted, skipped=skipped, pruned=pruned)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Rebuild the DB prompt catalog from data/prompts/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rewrite every prompt even if its content hash is unchanged.",
    )
    args = parser.parse_args()
    result = asyncio.run(sync_prompts(force=args.force))
    logger.info(
        "prompt catalog synced: %d upserted, %d skipped, %d pruned",
        result.upserted,
        result.skipped,
        result.pruned,
    )
