# 0019 — Knowledge-base maintenance: as-of dates and supersession

## Context

Every retrieval improvement so far (ADR 0012, 0017, 0018) assumed the corpus is *correct*. Nothing
addressed the corpus going *wrong* over time, which is the failure mode a business knowledge base
actually hits: a policy is revised, a report is restated, a number was wrong on upload.

Three gaps made this unmanageable:

1. **No in-place update path.** Each upload gets a fresh `/files/<key>`, so a corrected document is
   a different `DocumentFile`. `content_hash` skipping is a re-ingest optimization, not an update
   mechanism. The only correction workflow was "add the new file, delete the old one".
2. **Staleness was invisible to retrieval.** `Chunk` carried no temporal metadata. A 2023 policy and
   this month's revision retrieved with identical confidence, and neither the dense, sparse, nor
   graph channel could rank on recency — nor could the model even *mention* which was current,
   because it never saw a date.
3. **Deleting the old file destroyed the audit trail.** The one available correction workflow was
   also the one that made "what did this say in March, and what replaced it?" unanswerable.

Chunk-level editing was considered and rejected as the fix — see *Alternatives*.

## Decision

Two fields on `DocumentFile`, each with one enforcement point.

**`valid_from` — the content's as-of date**, caller-asserted, deliberately distinct from `created_at`
(a policy uploaded today may be last year's). It reaches retrieval through exactly one seam:
`ingestion.enrich` prefixes `"As of <date>."` onto every chunk's `context_header`. That single
placement covers all three channels for free — `context_header` is already prepended to the embedded
text (`ingestion.sync`), already scored by the cross-encoder (`retrieval.rerank`), and already spanned
by the `chunks.tsv` generated column (`to_tsvector(context_header || ' ' || text)`), so dense, sparse,
and rerank all see the date without a line of change in any of them. `tools.documents.search` repeats
it next to each citation, since the header is never shown to the model.

The prefix is **deterministic, not model-written**. `enrich` is best-effort (a per-chunk failure
leaves no header), so a date the model was merely *asked* to mention would vanish exactly when the
enrich pass degrades — silently, on some chunks and not others.

`_content_hash` covers `valid_from` as well as the parsed markdown. Without that, correcting a wrong
date would collide with the stored hash, skip the sync, and leave every chunk embedding the old date
with no way to fix it short of re-uploading the file. This is why `PUT /documents/{id}/files/{id}/valid-from`
returns 202 with an ingestion job rather than 204: the date is part of the embedded text, so setting
it *is* a re-embed, and that cost should be visible rather than hidden in a metadata write.

**`superseded_by_id` — a link to the replacement.** A superseded file is excluded from retrieval, but
its rows are retained: old citations still resolve, and the replacement history is auditable. This
replaces add-then-delete as the correction path.

Exclusion is enforced in two places, because the graph channel doesn't reach chunks the same way the
other two do:

- `_not_superseded_filter()` — a correlated `EXISTS`, mirroring `_principal_filter`, applied to
  `dense_search` (both the pgvector and Python paths) and `sparse_search`.
- `EntityStore._chunks_for_entities` — a resolved id set, applied at the `chunk_entities` link level.
  It must filter *there* rather than on the final chunk select, because that method truncates to
  `chunk_limit` before fetching chunks; filtering afterwards would let superseded chunks consume
  slots and silently shrink the graph channel's contribution.

Unlike the ACL filter, supersession **fails open**: a chunk with a NULL `document_file_id` (ingested
before the multi-file split) was never superseded by anything, and dropping every pre-split chunk out
of retrieval is a far worse failure than retrieving one nobody marked stale.

**Supersession is applied only after the replacement ingests successfully** (`IngestionJobState.DONE`),
never at request time. Ingestion runs in the background; marking the old file up-front would exclude
it while its replacement is still processing — a window where neither is retrievable — and a failed
ingest would leave the knowledge base permanently short a document. A stale answer is the lesser evil
against no answer.

## Consequences

- Correcting a document is now: upload → `POST /documents/{id}/files` with `supersedes` → done. The
  old file goes dark when (and only when) the new one is live. No gap, no lost history.
- Marking supersession is a **live retrieval change**, not bookkeeping. That's intended — a stale doc
  that still retrieves is the problem being solved — but it means the field is not a safe annotation.
- Dating a corpus is opt-in and manual. `valid_from` is asserted by the caller; nothing infers it from
  document content, and an undated corpus behaves exactly as before.
- The model can now *see* dates but is not *forced* to prefer recent sources — there's no recency term
  in the ranking. Whether that's needed is an open question, deliberately left for measurement via the
  ADR 0018 retrieval-eval harness rather than assumed.

## Alternatives considered

**Chunk-level editing (an admin "fix this chunk" surface).** Rejected. Chunk ids are regenerated on
every sync (`replace_for_document_file` deletes and re-inserts), so any per-chunk edit is destroyed by
the next re-ingest. Worse, `chunks.tsv` is a *generated* column while `embedding` is ORM-written: an
edit to `text` would silently update sparse search while leaving the dense vector matching the old
text, so the two channels would disagree and the model would be served a passage whose embedding is
about something else. Nothing would error. Chunks stay a derived artifact; corrections go upstream to
the file. A read-only chunk inspection surface has none of these problems and is worth having.

**Recency as a ranking term.** Rejected for now — it trades correctness for freshness on a corpus
where most documents are undated, and RRF fuses rank positions rather than scores, so a date term
has no natural home in it. Making the date *visible* (to the embedding and to the model) is the
cheaper half of the win; ranking on it can follow if the eval harness shows it's needed.

**Soft-delete / `enabled` flag per file.** Rejected as strictly weaker: it records that something is
off without recording *what replaced it*, which is the question a maintainer actually has. ACL
revocation already covers the "take this down now, no replacement ready" case.
