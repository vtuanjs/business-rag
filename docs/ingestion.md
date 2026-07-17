# Ingestion: how a document becomes searchable

This document walks through what actually happens between `POST /documents`
and a chunk showing up in `search_documents` results — the full
parse → chunk → enrich → expand → figures/entities → embed → upsert pipeline in
`src/ingestion/`.

## What this is

Ingestion turns one uploaded file (PDF, DOCX, PPTX, HTML, Markdown, plain
text) into rows in three tables — `chunks` (the retrieval unit), `figures`
(cropped+captioned images), and `entities`/`entity_relations` (a lightweight,
document-scoped knowledge graph) — plus a `documents` row tracking overall
status. It's the only place in the codebase that writes to those tables;
everything downstream (`retrieval/`, `search_documents`) only ever reads
them.

Two entry points reach the same pipeline: `POST /documents` (the API path —
`api.documents.create_document` → background task) and `just ingest`
(`ingestion.cli`, dev/testing without a running server). Both funnel through
`ingestion.jobs.run_tracked_sync`.

## Call sequence

```
POST /documents                                        (api/documents.py)
  -> ensure_document_placeholder()   creates a PENDING Document row if new
  -> create_pending_job()            creates a RUNNING IngestionJob row
  -> returns 202 {latest_job_id}     -- caller polls GET /ingestion-jobs/{id}
  -> background_tasks.add_task(_ingest_in_background)
       -> hydrates the uploaded object's bytes into a temp file
       -> run_tracked_sync(job=job)                      (ingestion/jobs.py)
            -> open_session(TraceSessionKind.INGESTION)   (observability.otel)
            -> sync_document(...)                         (ingestion/sync.py)
                 -> parse_document(path)                  (ingestion/parse.py)
                 -> chunk_document(parsed)                 (ingestion/chunk.py)
                 -> enrich_chunks(records)                 (ingestion/enrich.py)
                 -> expand_chunks(records)                  (ingestion/expand.py, gated)
                 -> extract_figures(parsed, records)        (ingestion/figures.py)
                 -> extract_entities(records)               (ingestion/entities.py)
                 -> _embed_chunks(records)                  (ingestion/sync.py)
                 -> chunk_store.replace_for_document(...)
                 -> figure_store.replace_for_document(...)
                 -> entity_store.replace_for_document(...)
                 -> document_store.set_status(READY)
            -> ingestion_job_store.finish(DONE | FAILED)
```

```mermaid
flowchart TD
    A["POST /documents\n{source_uri, title?, collection_id?}"] --> B["ensure_document_placeholder\n(new Document, status=PENDING)"]
    B --> C["create_pending_job\n(new IngestionJob, state=RUNNING)"]
    C --> D["202 response\n{latest_job_id}"]
    C --> E["background task:\nrun_tracked_sync"]

    E --> F["open_session(INGESTION)\n— OTel trace session"]
    F --> G["sync_document"]

    G --> H{"content_hash unchanged\nvs existing Document?"}
    H -- "yes" --> SKIP["skip entirely\n(zero embed calls)"]
    H -- "no / new document" --> I["parse_document\nDocling -> ParsedDocument + Markdown"]

    I --> J["chunk_document\nHybridChunker + hand-rolled overlap"]
    J --> K["enrich_chunks\n1 LLM call/chunk -> context_header"]
    K --> EX["expand_chunks (gated, best-effort)\n1 LLM call/chunk -> expansion\n(Doc2Query: questions + synonyms)"]
    EX --> L["extract_figures\ncrop + caption + embed captions"]
    EX --> M["extract_entities\n1 LLM call/chunk -> entities+relations"]
    L --> N["_embed_chunks\ncontext_header + expansion + text -> embedding"]
    M --> N

    N --> O{"any chunk embed\nfails or returns None?"}
    O -- "yes" --> FAIL["EmbeddingFailure\nDocument.status = FAILED, re-raise"]
    O -- "no" --> P["replace_for_document x3\n(chunks, figures, entities)"]
    P --> Q["Document.status = READY"]

    FAIL --> R["IngestionJob.finish(FAILED, error)"]
    Q --> S["IngestionJob.finish(DONE)"]
    SKIP --> S

    style H fill:#245,stroke:#08f
    style O fill:#543,stroke:#a80
    style FAIL fill:#543,stroke:#a80
    style Q fill:#353,stroke:#0a0
```

## Step by step

### 1. Parse (`ingestion/parse.py`)

`parse_document(path)` wraps Docling's `DocumentConverter`. OCR uses
`RapidOcrOptions` (bundled ONNX weights) instead of Docling's default —
deliberately no network/system-binary dependency, so ingestion works fully
offline. Returns a `ParsedDocument` wrapping Docling's internal document tree
plus a `.markdown()` method.

### 2. Content-hash skip (`ingestion/sync.py`)

Before doing anything else, `sync_document` hashes `parsed.markdown()`
(sha256, over the *parsed* text — not the raw uploaded bytes) and compares it
against the existing `Document.content_hash`. Unchanged → returns immediately
with `skipped=True`, zero embed calls. This is why re-uploading the same file
(or re-running `just ingest` on an unchanged path) is cheap.

### 3. Chunk (`ingestion/chunk.py`)

`chunk_document` runs Docling's `HybridChunker` — structure/tokenizer-aware,
so it never splits a table row or orphans a heading under the wrong
section. The tokenizer is the *same* one the embedding model uses
(`nomic-ai/nomic-embed-text-v1.5`), so the 512-token budget matches what
actually gets counted at embed time, not some other model's tokenization.

`HybridChunker` has no native overlap between chunks, so a hand-rolled
~15% overlap pass prepends the tail of the previous chunk's text onto the
next one — skipped across any boundary touching a table chunk (overlapping
into/out of a table would prepend garbage). Each resulting `ChunkRecord`
carries `page_no` and `section_path` (joined heading breadcrumb) pulled off
Docling's per-chunk metadata, used later for citations.

### 4. Enrich (`ingestion/enrich.py`) — contextual retrieval

`enrich_chunks` makes one cheap LLM call per chunk (`TaskType.CONTEXTUALIZE`,
concurrency-bounded, default 8 in flight) to produce a 1-2 sentence
*situating header* — document title + section + what the chunk is about.
This is Anthropic's "contextual retrieval" technique: a chunk like "The
policy applies for 30 days from purchase" is ambiguous on its own, but
`Refund Policy > Eligibility: the policy applies for 30 days from purchase`
embeds and full-text-matches far better.

The header is stored in `Chunk.context_header`, a **separate column** from
`Chunk.text` — it's prepended only to the text that gets *embedded*
(`_embed_chunks`) and reranked (`CrossEncoderReranker`), never shown to the
end user, who sees clean `text` in citations. Best-effort: an enrichment
failure for one chunk doesn't abort the document, it just leaves that
chunk's `context_header` `None`.

### 5. Expand (`ingestion/expand.py`) — Doc2Query, best-effort, gated

`expand_chunks` makes one cheap LLM call per chunk (`TaskType.DOC_EXPANSION`,
concurrency-bounded, default 8 in flight) that generates the *questions a user
might ask that this chunk answers*, plus synonyms/abbreviations — classic
Doc2Query document expansion. Terse or academic source prose often shares no
words with how a real user phrases the same need; folding predicted queries into
the chunk closes that vocabulary gap.

The result is stored in `Chunk.expansion`, a **third separate column** alongside
`text`/`context_header`. Like the header it is concatenated only into the
*embedded* text (`_embed_chunks`, order `context_header + expansion + text`) and
the `tsv` full-text column (`context_header || expansion || text`) — so it
widens **both** dense and sparse recall — but, unlike the header, it is
deliberately **excluded from the reranker input and the citation text** the user
sees, so synthetic queries never distort scoring or display. Best-effort per
chunk (a failure leaves `expansion` `None`) and **gated** by
`RagSettings.doc_expansion_enabled` (on by default); when off, the step is
skipped entirely. Not part of the content hash (LLM output is
non-deterministic), so toggling it takes effect on the next real re-ingest.
Rationale: [ADR 0022](adr/0022-document-expansion-doc2query.md).

### 6. Figures (`ingestion/figures.py`) — best-effort

`extract_figures` crops each Docling `PictureItem` to a PNG, uploads it to
`ObjectStore` (same key scheme as `/files` uploads), captions it via a
vision-capable model (`TaskType.CAPTION`), and embeds the caption so a figure
can be retrieved by its own relevance alongside text chunks. Each figure
links onto the nearest text chunk by page proximity (`Chunk.figure_key`).
Caption/embed failures degrade per-figure — the row still gets written with
`caption`/`embedding` left `None` — never abort the whole document, unlike a
text-chunk embedding failure (see step 8).

### 7. Entities (`ingestion/entities.py`) — best-effort

`extract_entities` makes one LLM call per chunk (`TaskType.ENTITY_EXTRACTION`)
to pull named entities and relations between them — a lightweight,
document-scoped knowledge graph, GraphRAG-style. Deduped by `(name, type)`
within the document's own extraction batch (no cross-document entity
resolution). Surfaced today only via `GET /documents/{id}/knowledge-graph`
for visualization — **not yet wired into retrieval**.

### 8. Embed (`ingestion/sync.py`'s `_embed_chunks`)

For each `ChunkRecord`, the text actually sent to the embedding model is the
non-empty parts of `context_header`, `expansion`, and `text` joined with
`"\n\n"` (any of the first two may be absent) — via
`ai_gateway.embeddings.embed_text` on the RAG embedding chain
(`nomic-ai/nomic-embed-text-v1.5`, 768-dim, `is_query=False` since this is
document-side embedding). This is the one step that's **not** best-effort:
any embed call raising, or returning `None` (model not loaded), raises
`EmbeddingFailure`. `sync_document` catches that one exception type, marks
the whole `Document` `FAILED`, and re-raises — a systemic embedding outage
must abort loudly rather than silently persisting a chunk with no vector
(which would make it permanently unfindable by dense search without anyone
noticing).

### 9. Upsert

`chunk_store.replace_for_document`/`figure_store.replace_for_document`/
`entity_store.replace_for_document` each delete-then-insert the document's
full set of rows — a whole-document replace, not a diff. `document_store.
set_status(READY, page_count=...)` closes out the run.

## Durability: `IngestionJob`

`ingestion.jobs.create_pending_job` writes an `IngestionJob` row (`state=
RUNNING`) *before* any parse/chunk/embed work starts — so a mid-run crash
leaves a durable "running" state rather than silence, and `POST /documents`
can hand the job id straight back to the client in the same response
(`latest_job_id`) instead of the client having to discover it later.
`GET /ingestion-jobs/{id}` polls this row. `run_tracked_sync` always
`finish()`es it — `DONE` on success (including a content-hash skip), `FAILED`
with the exception string on any raised error — and additionally forces
`Document.status` to `FAILED` if `sync_document` raised before it had a
chance to do so itself (anything before the embed step otherwise leaves the
document stranded at `PENDING`/`PROCESSING` with no visible failure anywhere
`GET /documents` shows).

A real `kill -9` can't run an except-handler, so this only covers
in-process errors — an outright process kill leaves a job stuck `RUNNING`
forever, the same honest limitation as every other in-process durability
marker in this codebase.

## Tracing

`run_tracked_sync` opens an OTel session (`TraceSessionKind.INGESTION`,
`observability.otel.open_session`) around the whole run and stamps the
resulting id onto `IngestionJob.trace_session_id`. `sync_document` itself
carries `@observe(kind=SpanKind.INGESTION)` as that session's root span, and
each pipeline step above gets its own `@observe(kind=SpanKind.FLOW_METHOD)`
child span (`ingestion.parse`, `ingestion.chunk`, `ingestion.enrich`,
`ingestion.expand`, `ingestion.figures`, `ingestion.entities`,
`ingestion.embed`) — the same
instrumentation depth chat gets. Browsable from `/admin`'s Documents tab
(click a row's history icon) via `GET /admin/documents/{id}/ingestion-trace`,
reusing the same session-drawer UI the chat/eval traces use. A no-op when
`OTEL_TRACING_ENABLED` isn't set — `trace_session_id` just stays `None`.

## Why this design

- **Content-hash skip, not a timestamp/ETag check** — the hash is computed
  over Docling's *parsed* markdown, not the raw file bytes, so a
  byte-identical re-upload and a source document that Docling happens to
  parse identically (e.g. metadata-only differences) both correctly skip.
- **`context_header` is a separate column, embedded but never shown** — lets
  retrieval quality improve (disambiguated chunks) without the citation UI
  ever showing the reader an LLM-generated summary sentence instead of the
  document's actual words.
- **Figures/entities are best-effort, embedding is not** — a missing caption
  or knowledge-graph entity degrades a nice-to-have; a missing chunk vector
  makes a whole passage permanently unfindable. The severities are
  deliberately asymmetric.
- **Whole-document replace, not incremental diffing** — chunk boundaries
  shift when *any* upstream text changes (a heading edit reflows every chunk
  after it), so partial updates would need to solve chunk-identity tracking
  across re-chunks for little payoff at this scale; a full replace is simple
  and correct.
