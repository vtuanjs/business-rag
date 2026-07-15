"""Keeps the Layer-1 domain catalog (`storages.postgres.AiToolDomain`) and the
Layer-2 tool catalog (`storages.postgres.AiTool`) in sync with the in-code
tool registry and `ToolDomain` taxonomy.

Why this exists: the 2-layer router narrows a query first by embedding
search over the domain exemplars (Layer 1a), then over the confirmed domain's
tool exemplars (Layer 2) — the executable tools live in code
(`tools.TOOL_REGISTRY`), while the taxonomy text/example queries
(`TOOL_DOMAIN_DESCRIPTIONS`, `DOMAIN_EXEMPLARS`, `TOOL_EXEMPLARS`, read via
`tools.exemplars` from `data/tool_exemplars/<domain>.yaml`) are data — neither
a callable nor a data file is persisted directly. So the catalogs (and their
exemplar tables) are discovery indexes *over* the tools/data that have to be
rebuilt whenever a tool's name/description/grouping, a domain's description,
or an exemplar set changes. `sync_tool_catalog` walks every raw tool and
every `ToolDomain`, upserts the parent metadata row, and rewrites its
exemplar rows — each exemplar being an example query embedded on its own
(retrieval ranks a tool/domain by MAX similarity across them). Run it via
`just sync-tools` (or `python -m tools.catalog`) after
adding/editing a tool, a domain description, or an exemplar set — it needs the
embedding model (`ai_gateway.embeddings.embed_text`) and Postgres reachable,
so it's an ops step, never part of the request path or the offline test
suite.

Exemplars are authored as data (`data/tool_exemplars/<domain>.yaml`, one file
per domain — description + `DOMAIN_EXEMPLARS` + `TOOL_EXEMPLARS` for every
tool in that domain), reviewed in PRs like any other change — a developer
(with an AI coding assistant) writes the example queries directly rather than
a runtime step generating them, so sync stays dependency-free of any chat
model.

Embedding is best-effort per row: an exemplar is still stored with a `None`
embedding when the model is unavailable, so a later sync (once embeddings
work) fills it in — the retriever simply skips null-embedding rows until
then.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import sys

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from ai_gateway.embeddings import embed_text, prewarm_embeddings
from tools import (
    DOMAIN_EXEMPLARS,
    RAW_TOOLS_BY_DOMAIN,
    TOOL_EXEMPLARS,
    TOOL_DOMAIN_DESCRIPTIONS,
)
from storages.providers import get_tool_catalog_store, get_tool_domain_catalog_store

logger = logging.getLogger(__name__)


class CatalogSyncResult(BaseModel):
    """Outcome of a catalog sync — parent `upserted`/`pruned` counts for each
    catalog (the tool catalog is Layer 2, the domain catalog Layer 1), plus
    the number of *exemplar* rows that got a real (non-`None`) embedding.
    Retrieval ranks over the exemplar tables now, not the parent
    `embedding` columns, so `*_exemplars_embedded` is the meaningful
    coverage signal. Skips are per-row and independent: `tools_skipped`
    counts tools whose in-code `tool_content_hash` matched the stored
    `AiTool.content_hash`, `domains_skipped` counts domains whose
    `domain_content_hash` matched the stored `AiToolDomain.catalog_hash` — each
    such row's (expensive) re-embedding was skipped entirely."""

    tools_upserted: int
    tools_pruned: int
    tool_exemplars_embedded: int
    tools_skipped: int
    domains_upserted: int
    domains_pruned: int
    domain_exemplars_embedded: int
    domains_skipped: int


def tool_discovery_text(tool: BaseTool) -> str:
    """The tool's name plus its description (which, by this project's
    tool-design rule, *is* the selection prompt — it says exactly when to use
    the tool). Embedded as the tool's implicit exemplar so a tool with no
    hand-authored `TOOL_EXEMPLARS` entry is still retrievable by
    description alone, rather than invisible."""
    return f"{tool.name}\n{tool.description}"


def tool_exemplar_texts(tool: BaseTool) -> list[str]:
    """A tool's Layer-2 exemplar set: its discovery text (always present, the
    graceful-degradation floor) plus any hand-authored `TOOL_EXEMPLARS`
    example queries."""
    return [tool_discovery_text(tool), *TOOL_EXEMPLARS.get(tool.name, [])]


def domain_exemplar_texts(domain, description: str) -> list[str]:
    """A domain's Layer-1a exemplar set: its `TOOL_DOMAIN_DESCRIPTIONS` text
    (always present) plus any hand-authored `DOMAIN_EXEMPLARS` example
    queries."""
    return [description, *DOMAIN_EXEMPLARS.get(domain, [])]


def tool_schema_json(tool: BaseTool) -> dict:
    """The tool's function-calling schema (OpenAI tool shape) — stored for
    reference/debugging; execution binds the live tool from `TOOL_REGISTRY`,
    not this JSON."""
    return convert_to_openai_tool(tool)


def _hash(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def tool_content_hash(tool: BaseTool) -> str:
    """A stable digest of everything a sync would write and embed for one
    tool — its name, description, function-calling schema and exemplar set.
    This *is* the change signal: `_sync_tools` compares it against the stored
    `AiTool.content_hash` and leaves a tool untouched when its in-code content
    is byte-for-byte unchanged since its last sync, independently of its
    sibling tools. It replaces the old hand-bumped `CATALOG_VERSIONS`
    integer with a signal derived from the content itself, so editing a
    tool/exemplar takes effect on the next `just sync-tools` with nothing to
    remember to bump."""
    return _hash(
        {
            "name": tool.name,
            "description": tool.description,
            "schema": tool_schema_json(tool),
            "exemplars": tool_exemplar_texts(tool),
        }
    )


def domain_content_hash(domain) -> str:
    """A stable digest of a domain's *domain-level* content only — its
    description and exemplar set, NOT its tools (each tool is hashed and
    skipped independently via `tool_content_hash`). `_sync_domains` compares it
    against the stored `AiToolDomain.catalog_hash` to leave a domain's Layer-1a
    exemplars untouched when its description/exemplars are unchanged."""
    return _hash(
        {
            "domain": domain.value,
            "exemplars": domain_exemplar_texts(domain, TOOL_DOMAIN_DESCRIPTIONS.get(domain, "")),
        }
    )


def _dedup(texts: list[str]) -> list[str]:
    """Drop duplicate/blank exemplar strings while preserving first-seen order
    — a hand-authored exemplar can coincide with the discovery text, and
    there's no point embedding the same string twice."""
    seen: set[str] = set()
    out: list[str] = []
    for text in texts:
        key = text.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


async def _sync_tools(embed, force: bool) -> tuple[int, int, int, int]:
    # `keep_names` covers *every* tool (skipped ones included) so prune never
    # deletes a tool we deliberately left untouched; only tools whose content
    # hash changed are re-upserted and re-embedded.
    keep_names: list[str] = []
    upserted = 0
    skipped = 0
    exemplars_embedded = 0
    async with get_tool_catalog_store() as store:
        stored = {} if force else await store.get_content_hashes()
        for domain, tools in RAW_TOOLS_BY_DOMAIN.items():
            for tool in tools:
                keep_names.append(tool.name)
                content_hash = tool_content_hash(tool)
                if stored.get(tool.name) == content_hash:
                    skipped += 1
                    continue
                # Parent row holds only routing metadata now — retrieval ranks
                # over the exemplar table, so the row carries no embedding. The
                # content hash is stamped on the row so the next run can skip
                # this tool until its content changes again.
                await store.upsert(
                    name=tool.name,
                    domain_id=domain.value,
                    description=tool.description,
                    schema_json=tool_schema_json(tool),
                    content_hash=content_hash,
                )
                texts = _dedup(tool_exemplar_texts(tool))
                pairs = [(text, await embed(text)) for text in texts]
                exemplars_embedded += await store.replace_exemplars(
                    tool_name=tool.name, domain_id=domain.value, exemplars=pairs
                )
                upserted += 1
        pruned = await store.prune(keep_names)
    return upserted, exemplars_embedded, pruned, skipped


async def _sync_domains(embed, force: bool) -> tuple[int, int, int, int]:
    keep_ids: list[str] = []
    upserted = 0
    skipped = 0
    exemplars_embedded = 0
    async with get_tool_domain_catalog_store() as store:
        stored = {} if force else await store.get_catalog_hashes()
        for domain, description in TOOL_DOMAIN_DESCRIPTIONS.items():
            keep_ids.append(domain.value)
            content_hash = domain_content_hash(domain)
            if stored.get(domain.value) == content_hash:
                skipped += 1
                continue
            await store.upsert(domain_id=domain.value, description=description)
            texts = _dedup(domain_exemplar_texts(domain, description))
            pairs = [(text, await embed(text)) for text in texts]
            exemplars_embedded += await store.replace_exemplars(
                domain_id=domain.value, exemplars=pairs
            )
            # Stamp the content hash we just synced at, so the next run can skip
            # this domain until its description/exemplars change again.
            await store.set_catalog_hash(domain.value, content_hash)
            upserted += 1
        pruned = await store.prune(keep_ids)
    return upserted, exemplars_embedded, pruned, skipped


async def sync_tool_catalog(embed=embed_text, *, force: bool = False) -> CatalogSyncResult:
    """Upsert one `AiTool` row per raw tool and one `AiToolDomain` row per
    `ToolDomain`, rewrite their exemplar rows from the in-code
    `TOOL_EXEMPLARS`/`DOMAIN_EXEMPLARS` (+ discovery text), then prune rows no
    longer in the code. `embed` is injectable so tests can supply a
    deterministic stub instead of calling a real embedding model.

    Skips are per-row and independent: a tool whose stored
    `AiTool.content_hash` matches its current in-code `tool_content_hash`, or a
    domain whose `AiToolDomain.catalog_hash` matches its `domain_content_hash`, is
    **skipped** — no re-embedding — so an unchanged deploy does no embedding
    work. Editing a tool/exemplar/description changes that row's hash and
    re-syncs just that row automatically; `force=True` rebuilds everything
    regardless (pruning of removed tools/domains still runs either way)."""
    tools_upserted, tool_exemplars_embedded, tools_pruned, tools_skipped = await _sync_tools(
        embed, force
    )
    (
        domains_upserted,
        domain_exemplars_embedded,
        domains_pruned,
        domains_skipped,
    ) = await _sync_domains(embed, force)
    return CatalogSyncResult(
        tools_upserted=tools_upserted,
        tools_pruned=tools_pruned,
        tool_exemplars_embedded=tool_exemplars_embedded,
        tools_skipped=tools_skipped,
        domains_upserted=domains_upserted,
        domains_pruned=domains_pruned,
        domain_exemplars_embedded=domain_exemplars_embedded,
        domains_skipped=domains_skipped,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Rebuild the tool-router catalogs from code.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild every domain even if its content hash is unchanged (otherwise "
        "unchanged domains are skipped).",
    )
    args = parser.parse_args()
    # `sync_tool_catalog` embeds best-effort per row (a genuinely transient
    # per-call failure shouldn't abort an otherwise-good sync), but that also
    # means a *systemically* unavailable embedding model — the huggingface
    # extra never installed — would silently write every row with a `None`
    # embedding and report success. Check the model actually loads before
    # doing any work, so that failure mode aborts loudly instead.
    if not asyncio.run(prewarm_embeddings()):
        logger.error(
            "embedding model unavailable — install the 'huggingface' extra "
            "(`uv sync --extra huggingface`) before running sync-tools, or every "
            "exemplar will be written with a null embedding"
        )
        sys.exit(1)
    result = asyncio.run(sync_tool_catalog(force=args.force))
    logger.info(
        "tool catalog synced: %d upserted (%d exemplars embedded), %d pruned, %d skipped",
        result.tools_upserted,
        result.tool_exemplars_embedded,
        result.tools_pruned,
        result.tools_skipped,
    )
    logger.info(
        "domain catalog synced: %d upserted (%d exemplars embedded), %d pruned, %d skipped",
        result.domains_upserted,
        result.domain_exemplars_embedded,
        result.domains_pruned,
        result.domains_skipped,
    )
