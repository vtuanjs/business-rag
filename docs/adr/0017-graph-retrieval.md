# 0017 — Knowledge-graph retrieval (GraphRAG)

## Context

Ingestion already extracts a lightweight, document-scoped knowledge graph — named entities and the
relations between them — via one cheap LLM call per chunk (`ingestion.entities`, GraphRAG-style).
Until now that graph was **visualization-only**: surfaced at `GET /documents/{id}/knowledge-graph`
and nowhere else. Retrieval (`search_documents`) ran purely over chunks: dense (pgvector) + sparse
(Postgres full-text), fused by RRF, cross-encoder reranked. The graph earned its extraction cost at
ingestion time but contributed nothing to answers.

The gap that kept it out of retrieval was structural: an `Entity` had no embedding (so a query
couldn't match it) and no link back to the `Chunk` it came from (so a matched entity couldn't be
turned into retrievable text). Relations connected entity→entity, never entity→chunk. Wiring the
graph in meant closing both.

## Decision

Make the knowledge graph a **third retrieval channel**, fused into the same RRF ranking as dense and
sparse — not a reranking tweak, a recall channel. Its value is multi-hop questions: the answer lives
in a chunk *connected to* the query's entities rather than lexically or semantically similar to the
query itself.

Two schema additions close the gap:

- `Entity.embedding` — a 768-dim vector (same RAG space as `Chunk`/`Figure`, ADR 0012) of
  `name` (+ `description`), HNSW-indexed. This is the graph's entry point: a query embedding matches
  nearest entities.
- `ChunkEntity` — a many-to-many association between a chunk and the entities extracted from it.
  One entity is deduped across every chunk it appears in, so it links to each; one chunk yields
  several entities. This is the bridge from a matched/expanded entity back to retrievable text.

Retrieval (`EntityStore.graph_search`, `retrieval.graph`) is then: embed the query → rank entities
by embedding similarity (the *seeds*) → expand `hops` (default 1) over `entity_relations` in either
direction → gather the chunks all those entities link to via `chunk_entities`, ACL-scoped by the
owning document (the same `_principal_filter` the chunk search uses). A chunk's score is the best
similarity among the entities linking to it — a seed's real similarity, or a small floor for a chunk
reached only through a hop-expanded neighbour — so directly-matched chunks outrank purely-expanded
ones. `search_documents` runs the channel concurrently with dense/sparse and hands all three lists
to `reciprocal_rank_fusion` (which was already N-ary), then reranks as before.

Ingestion threads chunk provenance through extraction (each deduped entity records the ordinals of
the chunks it came from), embeds each entity (best-effort), and builds the `ChunkEntity` rows once
chunks have ids (`ingestion.entities.link_chunk_entities`). Entity embedding is **best-effort** — a
failure leaves that node unsearchable but never aborts the file — unlike chunk embedding, which
still fails loudly (a null chunk vector would silently degrade the primary retrieval path).

It's config-gated: `RagSettings.graph_retrieval_enabled` (default on) plus entity/hop/chunk limits.
Off falls back to plain dense+sparse, so the channel can be A/B'd against the baseline through the
existing experiments infra (ADR 0014).

## Consequences

- **Breaking-ish, needs a re-ingest.** Existing documents have no entity embeddings and no
  `chunk_entities` rows, so the graph channel contributes nothing for them until they're re-ingested
  (`content_hash`-skip means an unchanged file is a no-op — re-ingest is a deliberate act). This is
  acceptable: the channel degrades to empty, never wrong, for un-migrated documents.
- **Cross-document bridging** (`graph_retrieval_cross_document`, default on) connects the islands
  that would otherwise limit this: `entity_relations` only ever link entities *within one document*,
  and the same real-world entity extracted into two documents is two separate rows with no edge
  between them. At each expansion hop we additionally treat entities sharing a normalized
  `(name, type)` as the same node across documents, so a chain like `Payments team (doc A) → Alice
  (doc A) ≡ Alice (doc B) → Atlas (doc B)` can traverse a fact split across two uploads. This is
  by default **exact name/type matching** — deterministic and interpretable. An opt-in **fuzzy**
  mode (`graph_retrieval_fuzzy`, off by default) additionally bridges embedding-similar entities
  above `graph_retrieval_fuzzy_threshold` cosine similarity, catching spelling/format variants
  (`"Alice Smith"` vs `"A. Smith"`) the exact match misses; off by default because it risks
  over-merging distinct entities and costs a nearest-entity scan per frontier node. Security:
  cross-document expansion can *reach* an entity in a document the
  caller can't see, so ACL is re-applied on the reached chunks (`ChunkEntity.document_id`), not only
  at the seed step — a bridge never leaks a document the caller lacks access to. Off restricts
  expansion to a single document's own subgraph.
- **Two embedding calls per entity's worth of text now happen at ingest** (chunk + entity), and one
  extra vector index. Entity text is short (name + one-line description), so the added embed cost is
  small relative to chunk embedding; the HNSW index is over far fewer rows than the chunk index.
- FK-ordering discipline: `chunk_entities` references both `chunks` and `entities`, neither of which
  has an ORM `relationship()` to it, so every delete/replace path emits bulk statements in explicit
  dependency order (`ChunkEntity` before `Entity`/`Chunk`) — the same hazard, and same fix, as the
  per-file delete (`delete_with_children`). Re-ingest replaces an entity's whole graph per file.
- Deliberately **not** built: relation-type-aware or weighted expansion (all edges expand equally),
  multi-hop beyond a configurable count (default 1 — 2+ hops over a noisy extracted graph pulls in
  loosely-related chunks fast), and community/summary nodes (Microsoft-GraphRAG-style global
  summaries). Start with one-hop local expansion; add weighting once traces show the channel's
  contribution and where it over-reaches.

Retrieval-side rationale builds on ADR 0012 (RAG embedding space / vector store) and ADR 0002's RRF
fusion; the always-bound nature of `search_documents` is ADR 0003's superseded-note precedent.
