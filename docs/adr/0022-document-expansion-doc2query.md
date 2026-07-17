# 0022 — Document expansion (Doc2Query) at ingestion

## Context

The retrieval stack (dense + sparse + graph, RRF-fused, cross-encoder reranked; ADR 0012, 0017) and
the *query*-side work (query transformation / HyDE; ADR 0018) both improve matching. One gap
remained on the *document* side: source chunks are indexed in the author's wording. Business
documents are often terse, formal, or acronym-heavy, while users search in their own colloquial
words — "how do I get my money back" against a chunk titled "Refund Eligibility". Contextual
retrieval (ADR's enrich step) situates a chunk in its document but does not bridge this
*vocabulary* gap.

Doc2Query is the standard fix: at ingestion, predict the questions a chunk answers (and its
synonyms/abbreviations) with an LLM, and index the chunk *together with* those predicted queries, so
lexical and semantic search both find it via the terms users actually type.

## Decision

Add an ingestion step, `ingestion.expand.expand_chunks` (`TaskType.DOC_EXPANSION`, LIGHT,
concurrency-bounded), that makes one cheap LLM call per chunk producing up to
`doc_expansion_max_questions` predicted user questions plus synonyms/abbreviations, joined into a new
`Chunk.expansion` column.

**Indexed into both channels, excluded from scoring/display.** `expansion` is concatenated into the
embedded text (`_embed_chunks`, order `context_header + expansion + text`) **and** the `tsv`
generated column (`context_header || expansion || text`), so it lifts dense *and* sparse recall —
this is the classic Doc2Query benefit, which is fundamentally a lexical-retrieval technique, so
dense-only would leave half the value on the table. But it is deliberately kept out of the
cross-encoder reranker input and the citation text shown to the user/judge (those stay
`context_header + text`): synthetic queries should change *what is found*, never *how it is scored* or
*what is displayed*.

**On by default, best-effort, gated.** `RagSettings.doc_expansion_enabled` (default `True`) — unlike
the opt-in graph-fuzzy / confidence-gate knobs (ADR 0018), this is a low-risk recall lift that never
drops or reorders results, so it ships on, matching the always-on contextual-retrieval enrich step.
A per-chunk failure leaves `expansion` `None` and never aborts the file (only a chunk *embedding*
failure is fatal, ADR's sync contract). Not part of the file content hash (LLM output is
non-deterministic, like `context_header`/entities), so toggling it takes effect on the next real
re-ingest, not a no-op hash re-check.

**tsv rebuild.** Because `chunks.tsv` is a Postgres generated column (created by hand-written
`op.execute` in migration e78315b1ac04, never expressible in the SQLModel class), the migration that
adds `expansion` also drops and recreates `tsv` with the new expression — the sanctioned exception to
the "never hand-author a migration" rule, for this one generated column only. Recreating (not
`ALTER ... SET EXPRESSION`) recomputes every existing row, so already-ingested chunks pick up the new
concatenation on re-ingest.

## Consequences

- **Recall lift on colloquial/keyword queries** against terse or jargon-heavy corpora, on both dense
  and sparse channels, measurable with `just eval-retrieval` (flip `DOC_EXPANSION_ENABLED`, run a
  labelled set twice, compare recall@k / MRR / nDCG).
- **Ingestion cost**: one extra LIGHT LLM call per chunk, concurrency-bounded — comparable to the
  existing enrich/entities passes. Query-time latency is unaffected (all work happens at ingest).
- **No scoring/display regression**: the reranker and citations never see the synthetic text, so a
  bad expansion can only fail to help, not actively mislead the model or the user.
- **Symmetry with query expansion (ADR 0018)**: HyDE expands the *query* toward document wording;
  Doc2Query expands the *document* toward query wording. They attack the same vocabulary gap from
  opposite ends and compose.
