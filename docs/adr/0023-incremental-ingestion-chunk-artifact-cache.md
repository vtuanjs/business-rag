# 0023 — Incremental re-ingestion: a content-addressed chunk-artifact cache

## Context

`DocumentFile.content_hash` (ADR 0019) is a sha256 over the whole parsed markdown plus the file's
`valid_from`. It answers exactly one question — *did this file change?* — and that is the only
granularity ingestion has. So a re-ingest is binary: identical file, zero work; one word different,
the entire pipeline reruns.

That makes the ordinary maintenance operation — correcting a paragraph of a policy and re-uploading
it via the `supersedes` path (ADR 0019) — cost the same as ingesting the document for the first time.
Concretely, per chunk, every re-ingest pays:

| pass | task | per unit |
|---|---|---|
| `ingestion.enrich` | `CONTEXTUALIZE` | 1 LLM call per chunk |
| `ingestion.expand` | `DOC_EXPANSION` | 1 LLM call per chunk |
| `ingestion.entities` | `ENTITY_EXTRACTION` | 1 LLM call per chunk |
| `ingestion.figures` | `CAPTION` | 1 **vision** call per figure |

A 200-chunk document is ~600 text calls plus a vision call per figure, and a one-paragraph edit
leaves 199 of those 200 chunks byte-identical. The tokens spent re-deriving them buy nothing.

Note what is *not* the problem: chunk **rows** being rewritten wholesale is correct and stays.
Chunk boundaries can shift anywhere in a file after an edit, and `chunks.tsv` is a Postgres generated
column while `embedding` is ORM-written — ADR 0019 already establishes that treating a chunk as an
editable record desyncs sparse from dense. The waste is in the *derivation*, not the persistence.

## Decision

Add `chunk_artifacts`, a **content-addressed cache of each per-chunk LLM pass's output**, consulted
by `enrich`/`expand`/`entities`/`figures` before they call a model. Chunk rows are still replaced
wholesale; only the expensive derivation becomes incremental.

**The key is the whole identity.** `cache_key` is a sha256 folding: the pass (`ChunkArtifactKind`),
the sha256 of the prompt's own text, the pass's salt (the document title, which all three text passes
put in the prompt), and the chunk text — or, for `CAPTION`, the sha256 of the cropped PNG's bytes.
Editing a `data/prompts/*.yaml` file therefore *misses* rather than serving text the current prompt
would never produce, and a retitled document re-derives rather than serving headers naming the old
title.

**The model id is deliberately not in the key.** A chain has fallbacks (ADR 0001), so which member
actually answered varies run to run; keying on it would produce a cache that only ever hits when the
same provider happened to be up both times — the worst of both worlds. The consequence is real and
accepted: after changing a task's tier or chain, already-ingested text keeps its old artifacts.
`ingestion_artifact_cache_enabled=false` is the escape hatch for exactly that case (A/B'ing a prompt
or model change on already-ingested text).

**Corpus-wide, not scoped to a document or file.** The alternative — reusing the *previous version's*
chunk rows, matched by text hash — needs no new table, but it can't cache entity extraction: an
`EntityRelation` has no chunk link, so per-chunk extraction output isn't reconstructible from
persisted rows, and 1 of the 3 text calls per chunk would keep re-running. Being corpus-wide also
means identical boilerplate (a shared cover page, a repeated legal footer) is derived once across
every document that carries it, and reuse survives deletion of the file it came from.

**Only successful calls are cached.** All four passes are best-effort and degrade to `None`. Caching
that would turn a five-minute provider outage into a permanently uncontextualized chunk, because the
retry would hit the cache instead of the model. `ArtifactCache.stage` is called inside the `try`,
after a successful return.

**A broken cache recomputes; it never fails an ingest.** Both `load` and `flush` swallow their
exceptions — a miss is always a safe answer. Writes tolerate a duplicate `cache_key` per row
(savepoint per insert): two files ingesting in parallel can carry the same chunk text, and losing that
race is a cache hit next time, not an error worth failing an ingest over.

**Batch-shaped, not per-chunk.** One lookup for the whole chunk list before any model call, one write
for the misses afterwards. A pipeline being optimized for cost must not acquire N round-trips of
latency in exchange. This is why `ingestion.figures` was split into two passes (crop/upload all, then
caption): the single loop had no point at which every crop's key was known.

**Hit/miss is traced.** Each pass stamps `artifact_cache_hits`/`artifact_cache_misses`/`_enabled` onto
its own span, so a suspiciously cheap re-ingest is attributable rather than merely surprising.

### What is deliberately *not* cached

**Chunk embeddings.** They are local (in-process bge-m3, ADR 0012) and cost no tokens — ~18 ms/query
on MPS, ~40 ms on CPU. For a 200-chunk document that is a few seconds against the hundreds of model
calls this ADR removes. Caching them would mean either a second vector column or JSON-encoded
1024-float payloads, for a rounding error.

**The as-of prefix.** Only the *model-generated* half of a `context_header` is cached; `valid_from` is
prefixed deterministically at use (`ingestion.enrich._with_as_of`). So `PUT
/documents/{id}/files/{file_id}/valid-from` — which by design re-runs the whole pipeline because the
date is embedded (ADR 0019) — now re-embeds under the new date without regenerating a single header.

**`doc_expansion_max_questions`.** The cached expansion payload is the model's *raw* questions and
synonyms rather than the joined string, so retuning the cap re-slices what is already stored. That is
why the cap is absent from the key.

**Entity merging.** What is cached is each chunk's raw extraction, before any merging. The dedup,
fuzzy-merge (`_merge_near_duplicate_entities`), and admin-alias passes all run over the whole document
on every ingest, so a cache hit never freezes a naming decision that later corpus-wide evidence — or
an admin's `/admin/entity-aliases` correction — would have changed.

## Consequences

- Re-ingesting an unchanged-but-not-hash-identical file (the `supersedes` correction path) drops from
  ~3 model calls per chunk to ~0. A one-paragraph edit costs 3 calls total instead of 3 × N.
- `just ingest` on a document that shares boilerplate with an already-ingested one starts partially
  warm.
- One new table. `chunk_artifacts` rows are small (JSON payloads, a few KB), grow with corpus
  *diversity* rather than re-ingest count, and have no retention job — `created_at` is there so
  age-based pruning is available if the table ever warrants it, but adding that job now would be a
  seam with no caller.
- A prompt edit correctly invalidates that pass's whole cache, so the first ingest after one is
  full-price. This is the intended behavior, not a regression.
- The update *workflow* is unchanged: `POST /documents/{id}/files` with `supersedes` remains the
  correction path, keeping old citations resolvable and the revision history auditable (ADR 0019).
  This ADR makes that path cheap; it does not add an in-place content-replace endpoint, which would
  trade the audit trail for flat storage.
