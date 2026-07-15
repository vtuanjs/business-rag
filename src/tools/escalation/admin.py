"""Maintenance CLI for the `tool_escalations` audit trail — reviewing the
"needs a real tool" backlog and retiring rows once one exists. Not wired
into the app; run via `just list-escalations` / `just promote-escalation
<id>` / `just delete-escalation <id>`.

Promoting alone doesn't retroactively fix an already-cached answer — see
`storages.providers.invalidate_embedding_cache`'s docstring — so `_promote`
also invalidates any `semantic_cache_entries` row saved with this
escalation's id as its `source_ref`, stopping stale-answer reuse
immediately, even before a real tool ships. `delete` is optional cleanup,
not required for that correctness; kept separate from `promote` so a
developer can choose to keep promoted rows as history.
"""

import argparse
import asyncio

from storages.providers import get_escalation_store, invalidate_embedding_cache


async def _list(tool_domain: str | None, limit: int) -> None:
    async with get_escalation_store() as store:
        rows = await store.list_pending(tool_domain=tool_domain, limit=limit)
    if not rows:
        print("No pending escalations.")
        return
    for row in rows:
        label = row.name or "(unnamed)"
        print(
            f"[{row.id}] {row.status} {label} "
            f"({row.source}/{row.tool_domain}, {row.created_at}) {row.question!r}"
        )
        print(f"    -> [{row.reply_schema}] {row.reply_payload!r}")


async def _promote(escalation_id: str) -> None:
    async with get_escalation_store() as store:
        row = await store.mark_promoted(escalation_id)
    if row is None:
        print(f"No escalation found with id {escalation_id!r}.")
        raise SystemExit(1)
    await invalidate_embedding_cache(escalation_id)
    print(f"Promoted [{row.id}] — excluded from the reuse cache from now on.")


async def _delete(escalation_id: str) -> None:
    async with get_escalation_store() as store:
        deleted = await store.delete(escalation_id)
    if not deleted:
        print(f"No escalation found with id {escalation_id!r}.")
        raise SystemExit(1)
    print(f"Deleted [{escalation_id}].")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List escalations with no tool yet")
    list_parser.add_argument("--tool-domain", default=None)
    list_parser.add_argument("--limit", type=int, default=50)

    promote_parser = subparsers.add_parser(
        "promote", help="Mark an escalation as covered by a real tool now"
    )
    promote_parser.add_argument("escalation_id")

    delete_parser = subparsers.add_parser("delete", help="Permanently delete an escalation row")
    delete_parser.add_argument("escalation_id")

    args = parser.parse_args()

    if args.command == "list":
        asyncio.run(_list(args.tool_domain, args.limit))
    elif args.command == "promote":
        asyncio.run(_promote(args.escalation_id))
    elif args.command == "delete":
        asyncio.run(_delete(args.escalation_id))


if __name__ == "__main__":
    main()
