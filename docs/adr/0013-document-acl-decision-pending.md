# 0013 — DocumentAcl / principal_ids: decision pending

## Status

**Undecided.** This record exists to frame the choice, not to make it — see `docs/checklist.json`
(section 3, "metadata filtering (tenant/ACL)"), which flagged this plumbing as scaffolded but
unwired to any product surface. Pick Option A or B below and update this ADR's status
(`Accepted — Option A/B`) when a maintainer decides; until then, treat the current behavior
(shared knowledge base, ACL plumbing inert) as intentional-by-default, not broken.

## Context

`storages/postgres/models.py` defines `DocumentAclPrincipalType` (`USER`/`ROLE`) and `DocumentAcl`
(`storages/postgres/models.py:516-545`) — a table granting one principal access to one `Document`,
documented as fail-closed: a caller that passes a `principal_ids` list (even `[]`) to
`ChunkStore.dense_search`/`sparse_search` only sees documents with a matching `DocumentAcl` row;
`principal_ids=None` is the unscoped/internal path that sees everything.

`retrieval/dense.py:9-27` and `retrieval/sparse.py` both accept and thread a `principal_ids`
parameter all the way down to the store layer — the retrieval-layer half of this feature is fully
built and typed.

None of it is wired to a real caller:

- `tools/documents/search.py` (`search_documents`, the sole caller of `dense_search`/
  `sparse_search` — unconditionally bound on every chat call) invokes both
  (`tools/documents/search.py:117-118`) without a `principal_ids` argument at all, so it always
  takes the unscoped path. Grepping the file for `principal_ids` returns nothing.
- No endpoint or ingestion path ever creates a `DocumentAcl` row — there is no admin/owner grant UI,
  no ingestion-time "share with" field, nothing in `api/documents.py` or `api/admin.py` that
  constructs one.
- `Document` (`storages/postgres/models.py:350-365`) has no `user_id` or owner column at all — it's
  a shared knowledge base by current design, and `GET /documents` lists every document to every
  authenticated user with no owner filter.

So today: every document is visible to every user, `DocumentAcl` rows are never created (the table
is always empty), and `principal_ids` is dead-but-typed plumbing — not an active security bypass
(nothing claims per-user scoping today), but a half-built feature that reads as "coming soon" to
anyone tracing the code without knowing this ADR exists.

## The decision

**Option A — build the missing product surface.**

Ship whatever's needed to make `DocumentAcl` a real, reachable feature:

- A grant/revoke surface — most likely an ingestion-time `principal_ids`/`shared_with` field on
  `POST /documents` (defaulting to "visible to uploader only" or "visible to everyone," a policy
  choice in itself), plus an admin or owner endpoint to grant/revoke access after the fact
  (`POST/DELETE /documents/{id}/acl` or similar).
- `tools/documents/search.py` starts passing the *calling user's* `principal_ids` (their own user
  id, plus whatever role principals they hold) instead of `None`.
- Since `Document` has no `user_id`, "owner" isn't defined yet either — Option A likely also means
  adding an owner column (or treating "creator of the first `DocumentAcl` row" as the owner,
  which is weaker and worth avoiding) and deciding what `GET /documents` should filter by for a
  non-admin caller.
- Migration cost: a new column on `Document` (if an owner field is added) plus a **backfill
  decision** for every document ingested before this ships — do existing documents become
  universally visible (an explicit `DocumentAcl`-bypass for "legacy" documents, or leaving them
  ownerless and internal-only) or does someone have to backfill grants for every row? Silently
  flipping `search_documents` to pass `principal_ids` without a backfill plan fail-closes every
  existing document at once — this is exactly the "one-line wiring fix" the checklist warns is not
  actually safe.
- What's saved: no rework of the schema or retrieval signatures — both already do the right thing,
  this is pure product/API surface on top of them.

**Option B — remove the unused plumbing.**

If a shared knowledge base is the permanent intended design (every authenticated user sees every
document — which matches the product's current behavior and every other subsystem's assumptions,
e.g. `tool_exemplars`/`business_data` views have no per-tenant concept either):

- Drop `DocumentAcl`/`DocumentAclPrincipalType` from `storages/postgres/models.py`, generate the
  Alembic migration to drop the table (`just db-makemigration`), and remove the `principal_ids`
  parameter from `ChunkStore.dense_search`/`sparse_search` and `retrieval/dense.py`/
  `retrieval/sparse.py`.
- Migration cost: low — the table is always empty in every current deployment (nothing writes to
  it), so dropping it loses no data. The retrieval-layer signature change is mechanical (a
  parameter with no live caller passing a non-`None` value).
- What's saved: one less concept to explain in `CLAUDE.md`/onboarding, no dead parameter threaded
  through three files, no future maintainer wondering why `principal_ids` exists but nothing ever
  sets it.
- What's lost: if per-user/per-department scoping *does* become a requirement later, this is
  rebuilt from scratch — including re-deriving the fail-closed semantics (zero rows = internal-only)
  that are already correct today and easy to get subtly wrong on a second attempt (e.g. forgetting
  that `principal_ids=[]` must still fail closed, not degrade to "no filter").

## Recommendation (mine, pending a real decision)

If forced to pick today: **Option B**, conditional on the product genuinely having no near-term
plan for per-user document boundaries. Reasoning: half-wired security infrastructure is worse than
either absent or complete — it invites a future contributor to assume `principal_ids` is load-
bearing (or to wire `search_documents` to pass it "since the plumbing's already there," which, per
Option A's migration note, silently fail-closes every existing document with no backfill). Nothing
in the current product surface (`GET /documents` has no owner filter, no admin grant UI exists, no
ingestion path collects a principal) suggests per-user scoping is imminent, and Option A's real
cost isn't the retrieval code — it's the owner/backfill policy decision it forces, which is a
product question, not a technical one, and shouldn't be answered implicitly by leaving dead code in
place. If a maintainer already knows per-user scoping is coming within a near-term horizon, that
tips it to Option A instead — the schema and retrieval-layer work would then be worth keeping as a
head start. This paragraph is a recommendation, not the decision; whoever owns this product's
access-control roadmap should confirm one way or the other and update this ADR's status.
