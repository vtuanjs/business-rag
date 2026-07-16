# 0003 — Escalation: audit trail vs. semantic cache split

> **Superseded**: the escalation tool domain (`tools.escalation`, `ToolEscalation`) was removed
> when this project converted from an AI tutor to a business-RAG backend — there is no
> "fallback stronger-model" tool anymore (a query with no relevant document match just gets an
> honest "I don't know"). The generic `semantic_cache_entries` table/`SemanticCache` mechanism
> this ADR describes survives as reusable infra; only the escalation-specific coupling described
> below is gone. Kept for historical context.

## Context

Escalation is the catch-all for computational questions no domain tool covers. Each answer is worth (a) reusing if the question recurs, and (b) recording so a recurring gap can be promoted into a real tool. These were briefly served by **one** table (`ToolEscalation` doubling as the semantic-cache backend).

## Problem with one table

A cache **hit** reads a stored answer without generating a new event. With a shared table, a repeat question silently stopped appearing in the audit trail — under-counting the very "recurring gap" signal the promote/review workflow depends on. The more a gap recurred, the *less* it looked like it needed a tool.

## Decision

Two separate tables, linked only by an opaque `source_ref`:

- `tool_escalations` (`ToolEscalation`) — pure audit trail, **one row per actual model call**. `promoted_at IS NULL` = backlog. Reviewed via the CLI (`just list-escalations`/`promote-escalation`/`delete-escalation`) and the admin UI (`/admin/escalations*`, `NEW→IN_PROGRESS→QA→DONE`/`SKIPPED`).
- `semantic_cache_entries` (`SemanticCacheEntry`) — the reusable-answer cache, keyed by embedding similarity.

On a cache miss, `EscalationAgent` does two independent best-effort writes: the audit row, then `cache.set(source_ref=<audit id>)`. A cache hit writes neither.

## Consequences

- Resolving an escalation retires its cached answer: terminal statuses (`DONE`/`SKIPPED`) make `find_similar` exclude the entry via the `source_ref` join; `promote-escalation` additionally calls `invalidate_embedding_cache(id)`. A promoted question stops being served its stale fallback even before a real tool exists.
- This is the **one** place the otherwise-generic semantic cache is coupled to `ToolEscalation`'s lifecycle.
- Everything (embedding, both writes, lookups) is best-effort — any failure degrades to "always escalate, skip the side-effect," never a student-facing error.

## Related

- Escalation runs `EscalationModule` at HEAVY with `thinking=True`. Thinking is only *real* on a direct `anthropic:`/`google_genai:` id (dispatched on the literal provider prefix), so on the default AnyAPI-routed HEAVY chain it's a safe no-op — still a strong model, just not literally "thinking." Point `TASK_MODEL_CHAINS` at a direct Anthropic/Google id to engage it.
- Every answer gets `STABILITY_NOTE` appended — it came from a fallback reasoning model, not a verified calculator tool.
