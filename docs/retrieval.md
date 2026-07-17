# Retrieval: how `search_documents` answers a query

This document walks through what happens when the chat model calls
`search_documents` — the hybrid dense+sparse search, fusion, and reranking
pipeline in `src/retrieval/`, consumed by exactly one caller,
`tools/documents/search.py`.

## What this is

`search_documents` is the RAG core: given a natural-language query, it
returns up to 5 numbered, citable passages pulled from whatever's been
ingested (see `docs/ingestion.md`). It's **unconditionally bound** on every
chat call — not routed through the 2-layer tool router like
`query_business_data` is — because grounding answers in the knowledge base is
the point of this whole backend, not an optional capability the model has to
be steered toward.

Two independent retrieval strategies run in parallel and get combined,
because they catch different kinds of query:

- **Dense (embedding) search** finds semantically similar passages even when
  the wording doesn't match — "how do I get my money back" retrieves a chunk
  about "refund policy" even with zero shared words.
- **Sparse (full-text) search** finds exact terms dense search can miss or
  underweight — a product SKU, an exact clause number, a proper noun.

## Call sequence

```
model requests search_documents(query="...")
  -> _search(query)                                    (tools/documents/search.py)
       -> asyncio.gather(                                concurrently:
            dense_search(query)                            (retrieval/dense.py)
              -> embed_text(query, is_query=True)
              -> chunk_store.dense_search()                pgvector cosine distance
            chunk_store.sparse_search(query)               (storages/postgres/store.py)
              -> ts_rank over the tsv generated column
          )
       -> reciprocal_rank_fusion(dense_results, sparse_results)  (retrieval/fuse.py)
       -> get_reranker().rerank(query, fused, top_k=5)            (retrieval/rerank.py)
       -> _document_titles(reranked)                       one lookup for citation text
       -> _format_results(reranked, titles)                 "[1] Title, p.3, Section\n..."
       -> wrap_untrusted_data(formatted)                     defense-in-depth wrapper
  -> formatted passages returned to the model as the tool result
```

```mermaid
flowchart TD
    Q["Model calls search_documents(query)"] --> P["asyncio.gather — run concurrently"]

    P --> D["Dense search\nembed_text(query, is_query=True)\n-> pgvector cosine distance\nLIMIT 20"]
    P --> S["Sparse search\nwebsearch_to_tsquery(query)\n-> ts_rank over tsv\nLIMIT 20"]

    D -- "embedding model unavailable\nor call raises" --> DE["[] (degrade, never raise)"]
    S -- "non-Postgres dialect" --> SE["NotImplementedError\n(caught by gather, degrades to [])"]

    D --> F["reciprocal_rank_fusion\nrank-position only —\nnever compares raw scores"]
    DE --> F
    S --> F
    SE --> F

    F --> R{"cross-encoder model\nloaded?"}
    R -- "yes" --> R1["CrossEncoderReranker\nscore(query, context_header + text)\ntop 5 by score"]
    R -- "no / load failure" --> R2["degrade: keep RRF order,\ntake first 5 unreranked"]

    R1 --> T["look up document titles\n(best-effort, [] on failure)"]
    R2 --> T
    T --> FMT["format as [1]..[5] with\ntitle, page, section, figure ref"]
    FMT --> WRAP["wrap_untrusted_data\n— delimits as untrusted for the provider wire format"]
    WRAP --> OUT["Tool result string\nreturned to the model"]

    style D fill:#245,stroke:#08f
    style S fill:#245,stroke:#08f
    style R1 fill:#245,stroke:#08f
    style DE fill:#543,stroke:#a80
    style SE fill:#543,stroke:#a80
    style OUT fill:#353,stroke:#0a0
```

## Step by step

### 1. Dense search (`retrieval/dense.py`)

`dense_search` embeds the query (`ai_gateway.embeddings.embed_text`, RAG
chain, `is_query=True` — Nomic v1.5 is asymmetric, trained with a
`"search_query: "` prefix on the query side vs. `"search_document: "` on the
document side at ingest time, so this flag matters) then asks
`ChunkStore.dense_search` for the 20 nearest chunks by pgvector cosine
distance (lower = closer). Degrades to `[]` — never raises — if the
embedding model isn't loaded, which is why the caller wraps both searches in
`asyncio.gather(..., return_exceptions=True)` and treats either result as
optional.

### 2. Sparse search (`retrieval/sparse.py` / `PostgresChunkStore.sparse_search`)

Postgres full-text search: `websearch_to_tsquery(query)` matched against
`Chunk.tsv` — a Postgres-*generated* `tsvector` column (declared via
`sa.Computed(...)` in the Alembic migration, not in the SQLModel class,
since SQLModel has no portable way to express a generated column), backed by
a GIN index. Ranked by `ts_rank`. Deliberately **Postgres-only** — raises
`NotImplementedError` on any other dialect rather than silently returning
wrong or partial results on a database that can't actually do this.

Both searches accept `collection_id` (scope to one collection) and
`principal_ids` (`DocumentAcl`-based access filtering — a document with zero
ACL rows is only reachable when the caller passes `principal_ids=None`; any
caller passing a list, even `[]`, fails closed against a document with no
matching grant) as optional filters, applied as SQL `WHERE` clauses before
ranking — never a post-filter after the fact.

### 3. Fusion (`retrieval/fuse.py`) — Reciprocal Rank Fusion

Dense results are cosine distances; sparse results are `ts_rank` scores —
two incomparable scales. RRF sidesteps that by using **rank position only**:
each chunk's fused score is `sum(1 / (k + rank))` across every list it
appears in (`k=60`, rank 0-indexed), so a chunk that both strategies ranked
highly outranks one that only one strategy found, without ever comparing a
cosine distance to a `ts_rank` value directly.

### 4. Rerank (`retrieval/rerank.py`)

`CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3` by default,
`sentence_transformers.CrossEncoder`, loaded once per process via
`ai_gateway.reranking`) scores `(query, candidate_text)` pairs, where
`candidate_text` is `context_header + "\n\n" + text` — **the same text that
was embedded at ingest time** (`docs/ingestion.md` step 7), not bare `text`.
Scoring the raw text would rerank against something the chunk wasn't even
found by. Narrows the fused list down to the top 5. If the cross-encoder
can't load, `rerank_scores` returns `None` and the reranker degrades to the
RRF order, unreranked, taking the first 5 — never raises, never blocks a
reply on the model being available.

### 5. Formatting and provenance (`tools/documents/search.py`)

`_document_titles` does one batched lookup for the document titles behind
the final 5 chunks (best-effort — a lookup failure just means citations show
without a title, not a failed search). `_format_results` renders each result
as `[N] Title, p.<page>, <section path> (figure: <key>)` followed by the
chunk's clean `text` — the numbered citation format the chat prompt is
written to reference inline (`[N]`). The whole formatted string is passed
through `wrap_untrusted_data` before being handed back as the tool result —
every `ToolMessage` sent to a provider is delimited as untrusted data
(defense-in-depth against a retrieved chunk's text containing an injected
instruction), a gateway-level convention this tool participates in like every
other.

## Tracing

The whole call carries `@observe(kind=SpanKind.RETRIEVAL)`. When tracing is
enabled, the span's metadata (`update_current_span`) records
`dense_count`/`sparse_count`/`fused_count`/`result_count` plus, per surfaced
result, `document_id`/`document_title`/`chunk_id`/`page_no`/`section_path`/
`figure_key`/`score` — so a trace answers not just "did a search happen" but
"which document/chunk did this reply actually ground on."

## Tuning: optional retrieval features (read before flipping a flag)

Beyond the always-on dense + sparse channels above, the pipeline
(`retrieval/pipeline.py`, the shared core behind both `search_documents` and
`just eval-retrieval`) has extra channels and gates, each a `RagSettings`
toggle. Two are **on** by default because they lift recall at low risk; two
are **off** by default because enabling them blindly can make results *worse*.
This section is the decision guide for the two off-by-default ones — the
rationale lives in [ADR 0017](adr/0017-graph-retrieval.md) (graph) and
[ADR 0018](adr/0018-retrieval-quality-query-transformation-confidence-eval.md)
(expansion + confidence).

| Feature | Setting | Default | What it adds |
|---|---|---|---|
| Graph channel | `graph_retrieval_enabled` | **on** | 3rd channel: query → nearest entities → hop over relations → their chunks (multi-hop recall) |
| Cross-document graph bridge | `graph_retrieval_cross_document` | **on** | Graph hops bridge entities with the *same exact* `(name, type)` across separate uploads |
| Query expansion | `query_expansion_enabled` | **on** | LLM rewrites/decomposes the query + drafts a HyDE passage; each runs an extra dense search, all fused |
| **Fuzzy entity bridge** | `graph_retrieval_fuzzy` | **off** | Also bridges entities whose *embeddings* are within `graph_retrieval_fuzzy_threshold` (0.85) — catches "Alice Smith" ≈ "A. Smith" |
| **Confidence gate** | `retrieval_min_confidence` | **off** | If the top reranked score is below this, prefixes a caution note so the model hedges (never drops passages) |

### Should I enable `graph_retrieval_fuzzy`?

- **Upside:** higher recall on multi-hop questions where one real entity
  appears under name variants across different files, which the exact
  `(name, type)` bridge misses.
- **Risk — false merges:** two *distinct* entities with similar
  names/descriptions get merged, so the graph channel pulls the wrong chunks
  in. The `0.85` threshold is corpus-dependent and wants tuning.
- **Cost:** a nearest-entity scan per frontier node during hop expansion —
  slower graph searches.
- **What mitigates it:** graph is only one of several fused channels; the
  cross-encoder rerank tends to sink spurious matches. Real-world risk is
  lower than the theoretical worst case, but non-zero.
- **Verdict: worth an A/B.** It's a recall feature, so measure it with the
  retrieval harness (below). Keep it on only if recall@k / MRR / nDCG improve
  without precision regressing; retune `graph_retrieval_fuzzy_threshold` per
  corpus if needed.

### Should I enable `retrieval_min_confidence`?

- **The trap — the threshold is on the reranker's raw score scale, not
  [0, 1].** The gate compares `reranked[0].rrf_score` *after* a real rerank,
  where that field has been overwritten with the cross-encoder's **raw score**
  (`retrieval/rerank.py`). `BAAI/bge-reranker-v2-m3` emits raw logits (can be
  negative), **not** a 0–1 probability. The `0.3` in the settings comment is
  an illustration, not a recommended value.
- **Consequence of guessing:** set it too high and *almost every* answer gets
  the caution note → the model over-hedges and perceived quality drops. Too
  low and it never fires. There is no safe default, which is why it ships
  disabled.
- **What mitigates it:** the note never *drops* passages, so a mis-set
  threshold degrades gracefully (over-hedging, not lost data).
- **Verdict: don't enable until you've looked at real scores.** First observe
  the distribution of the `retrieval_confidence` trace score
  (`trace_scores`, via the `/trace` skill or `/admin`) on live traffic, pick a
  threshold from that distribution, then evaluate the *effect* with the
  answer-quality golden set (`just eval`) — specifically the
  `honest_when_unknown` / `hallucination` criteria — because this is a
  hedging/answer-quality knob, **not** a recall knob. `just eval-retrieval`
  won't measure it.

### How to A/B a retrieval flag (no env change, no restart)

Both flags are `RagSettings`, and the retrieval-eval harness takes an injected
`RagSettings`, so an admin can A/B per run:

1. Import a labelled dataset (`{id, query, relevant_chunk_ids}`):
   `POST /admin/retrieval-datasets/import`.
2. Run it twice with per-run overrides — `POST /admin/retrieval-evals/runs`
   with `config` set to `{"graph_retrieval_fuzzy": false}` then `true`.
3. Compare aggregate recall@k / precision@k / MRR / nDCG across the two runs
   in `/admin` (or `GET /admin/retrieval-evals/runs/{id}`).

CLI equivalent (needs a live corpus + labels): `just eval-retrieval <dataset>`,
flip the flag, run twice, compare. Same shared pipeline either way, so the
harness measures production, not a lookalike.

## Why this design

- **Two independent strategies, fused by rank not score** — embedding search
  alone misses exact-term queries (SKUs, clause numbers); full-text alone
  misses paraphrases. Fusing by rank avoids the trap of trying to normalize
  cosine distance and `ts_rank` onto a shared scale, which they fundamentally
  aren't.
- **Reranking on the *embedded* text, not raw `text`** — otherwise a chunk
  could be found by one representation and scored by another, which would
  systematically penalize chunks whose situating header is what made them
  findable in the first place.
- **Every failure mode degrades toward "fewer results," never toward
  "raise"** — a missing embedding model, a reranker that can't load, a
  title lookup that fails: each one narrows what comes back rather than
  taking down the tool. `search_documents` itself catches everything and
  returns `"Search is temporarily unavailable."` as a last resort, since a
  tool must never raise into the model's tool loop.
- **`search_documents` is unconditionally bound, not routed** — unlike
  `query_business_data` (routed through the 2-layer exemplar router, ADR
  0002), grounding in the knowledge base isn't a capability to select among
  others; it's assumed relevant to nearly every chat turn in a RAG backend.
