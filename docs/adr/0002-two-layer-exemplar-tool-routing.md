# 0002 — Two-layer exemplar-based tool routing

## Context

~60 raw tools across domains. The master LLM can't be shown every schema, and a per-task domain allowlist was brittle. Early routing embedded each `ToolDomain`'s *description* and ranked by similarity.

## Problem with description-based routing

A short, low-signal query (`"2313 x 3333 = ?"`) matches a domain's abstract *description* at noise level (~0.10), often ranking the wrong domain above the right one (e.g. chemistry above math on a pure multiplication) — dropping the correct domain before the confirming LLM ever saw it. A bigger candidate limit doesn't fix this: the limit bounds what the Layer-1b LLM reads, so it can't grow with the domain count.

## Decision

Route in two layers, ranking against **exemplars** (concrete example queries), not descriptions:

- **Layer 1a** — embed the query, rank domains by MAX similarity across each domain's exemplars (`ai_tool_domain_exemplars`, pgvector cosine, `LIMIT domain_retrieval_limit`). Same query matches a concrete example (~0.85) far better than a description (~0.10). Exemplar ranking (not a bigger limit) keeps the right domain in the fixed candidate slice as the taxonomy scales to dozens of domains.
- **Layer 1b** — `RouterModule` (`TaskType.ROUTER`, LIGHT) confirms/rejects one candidate and self-rates `confidence`.
- **Layer 2** — rank the confirmed domain's tools by MAX similarity across their exemplars (`ai_tool_exemplars`), bind directly to the master LLM.

Exemplars live in dedicated child tables (`AiToolExemplar`/`AiToolDomainExemplar`), one embedded example query per row — separate from the parent catalog rows so a domain's identity is embedded once as a small curated set, not re-derived by scanning all its tools. A tool/domain with no hand-authored exemplars falls back to its discovery text (name+description) as an implicit exemplar, so it degrades to description-only matching rather than becoming unretrievable.

## Consequences

- No per-task domain allowlist — every call searches the whole taxonomy; adding a domain makes it reachable by every task once synced.
- The per-domain `ToolDomainAgent` sub-agents (a second LLM loop per domain) were **removed** — the router already narrows to the domain before the master LLM sees any schema, so the extra loop bought nothing.
- Degraded outcomes still return a *usable* selection (bind only `escalation_tools_agent`), never a broad rebind of every domain.
- Catalogs are discovery indexes over the in-code tools; `just sync-tools` rebuilds them (content-hash-gated per row). See the "Adding a tool" steps in CLAUDE.md.

## Update (2026-07-19) — Layer 1a removed

**Layer 1a (the embedding-ranked domain search) is gone.** Layer 1b — now just "Layer 1" — reads the enabled domains from a plain `SELECT` (`ToolDomainCatalogStore.enabled_domain_ids`). Layers 1 and 2 remain; only the domain *retrieval* step was dropped.

### Why

This ADR's context assumed the taxonomy would grow "to dozens of domains", with the candidate limit as the binding constraint. That is not how the codebase went. The shape that actually emerged is the opposite:

- **Domains: few** (`data`, `calendar`, `math`) and expected to stay that way.
- **Tools per domain: many** — `data` is intended to hold hundreds of curated query tools.

With 3 domains and `domain_retrieval_limit = 8`, Layer 1a could not narrow anything: it returned every domain, every time. It was a provable no-op costing one embedding pass and one pgvector query per chat turn, plus a distinct failure mode (`router_degraded=domain_catalog_error`) on a step that had no decision to make.

### Consequences

- One less embedding + one less vector search per turn; the router's remaining LLM call is unchanged.
- `domain_retrieval_limit` / `DOMAIN_RETRIEVAL_LIMIT` deleted. `tool_retrieval_limit` is now the only routing limit that has to scale, and it is the one that matters — Layer 2 is where hundreds of candidates get narrowed to five.
- The exemplar *rationale* still stands unchanged for Layer 2: a concrete example query out-matches an abstract description, and that is what picks the right tool inside a large domain.
- `ai_tool_domain_exemplars` is still written by `just sync-tools` and still shown in `/admin`, but nothing ranks against it any more. Dropping the table (and each YAML's `domain_exemplars:` block) is a follow-up — it needs a migration plus an admin/web change, so it was kept out of this change.
- If the taxonomy ever does grow to dozens of domains, reinstate Layer 1a — the exemplar tables it needs are still there.

## Update (2026-07-22) — Re-route every round; verify before accepting a final answer

**Problem.** Layer 1 confirms exactly one domain, and `agents.flows.rag_flow.RagFlow.chat_reply` used to call it once, before the tool loop started, binding that one domain's tools for the *whole turn*. The bounded tool loop (`max_tool_rounds`) already supported calling several tools across several rounds — but only ever from whichever single domain round 0 happened to route to. A query needing two domains (a data lookup, then a calculation on the result) silently lost the second domain: its tools were never bound, no matter how many rounds were left.

**Decision.** Two changes, both in `agents.flows.rag_flow.RagFlow.chat_reply`, neither touching Layers 1/2 themselves:

1. **Re-route every round**, not once per turn. `ToolRouter.select_tools` gained an optional `context` (`RouterInput.context`) — a rendering of this turn's tool results so far (`RagFlow._tool_progress_context`). Each round calls Layer 1+2 fresh with that context, so once round 0's domain's tool has run, round 1 can confirm a *different* domain (or none) based on what's actually still missing — the router prompt (`data/prompts/router.yaml`) now explicitly tells it to judge what's left, not just what the raw query superficially matches. `tool_choice="required"` (`_FORCE_TOOL_CHOICE`) still only forces round 0 — later rounds must stay free to answer from what they have.
2. **Verify before accepting a final answer — merged into the SAME call as the next round's routing.** A tool-loop round with no requested tool calls used to be trusted as final immediately. Now, when routing has confidently matched a domain at least once this turn (`any_domain_matched` — deliberately *not* "any tool ran", so a plain `search_documents` reply or a `raw_tool_names`-pinned task pays nothing extra), the draft goes through `ToolRouter.verify_and_route` first: does it actually satisfy the request, or did the loop stop one round early? This reuses `RouterModule` itself rather than a separate module — `RouterInput.draft_answer` carries the draft, and `RouterOutput.complete` carries the verdict, so the SAME LLM call that judges completeness also picks the next domain when it's incomplete (`RouterOutput.domain_id`, same field a plain classify call sets). A standalone verify-then-reclassify would cost two sequential round-trips on a rejection — the exact path this feature was already making slower; merging them makes a rejection cost the same one round-trip a plain re-route always did. `RagFlow.chat_reply` threads the picked selection through as `pending_selection`, so the round right after a rejection skips its own classify call entirely. A rejection appends a model-facing nudge for an already-streamed round (`round_num > 0`) — the streamed text itself is never retracted, only extended. A repeat of the identical rejected draft is accepted rather than re-verified forever; the whole mechanism shares the existing `max_tool_rounds` budget, no separate counter.

**Consequences.**

- No *new* module and no extra call shape: `verify_and_route` is `_confirm` (the same Layer-1 LLM call `_classify` makes) with `draft_answer` set, sharing `_resolve_domain`'s validation logic. `RouterOutput` gained one field (`complete`, default `True` so a plain classify call never has to think about it) instead of a parallel `VerifyAnswerOutput` schema.
- One more LIGHT-tier call in the specific case that used to silently fail (routing matched a domain this turn, and a round's reply looks final) — not on every turn, and not on `search_documents`-only or pinned-tool turns. A rejection costs exactly one extra round-trip (the merged call), never two.
- `verify_answer_enabled` (`RagSettings`, default on) is the kill switch if this needs to be turned off without a deploy.
- Round 0's model call stays buffered (nothing streamed yet), so a round-0 rejection is discarded outright — no partial text was ever shown. Rounds after 0 stream live (`RagFlow._stream_round`), so a rejection there keeps the streamed text and continues the same stream rather than hiding what the user already saw.
