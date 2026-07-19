# 0012 — RAG embedding model and vector store choice

## Context

Two embedding spaces exist in this codebase and must never be compared against each other: a 384-dim general-purpose space for the tool/prompt/criteria catalogs (`Settings.embedding_model`), and a separate 1024-dim space for RAG document/figure chunks (`RagSettings.rag_embedding_model`, a single model rather than a chain — see the amendment below). This record covers the second — the choice that actually determines retrieval quality over ingested business documents — plus the vector store it's paired with. Neither had a written rationale before this record; both existed only as code/comments (`ai_gateway/embeddings.py`, `storages/postgres/models.py`).

## Decision

**Embedding model: `nomic-ai/nomic-embed-text-v1.5`.**
- Runs in-process via `langchain-huggingface`/`sentence-transformers` — no extra network hop, no per-call API cost, consistent with this project's "own the ingestion pipeline" posture (Docling parsing is already local).
- Asymmetric (trained with `"search_document: "` / `"search_query: "` task prefixes) — a real retrieval-quality lever most open symmetric embedders don't offer, worth the extra bookkeeping (`embed_text(..., is_query=...)`, `ai_gateway/embeddings.py`).
- 768-dim — a deliberate middle ground: enough capacity for business-document semantics without pgvector/HNSW's cost scaling as badly as a 1024+/3072-dim model would at this project's expected corpus size (internal business documents, not web-scale).
- Trade-off accepted: requires `trust_remote_code=True` (a custom modeling file) and the `einops` dependency — a larger trust surface than a stock `sentence-transformers` model. Accepted because the model is pinned by exact name/revision and loaded from HuggingFace Hub, not arbitrary user input.
- No MTEB-vs-own-eval benchmarking bake-off was run before adopting it; the choice was made on the criteria above (local, asymmetric, dimension trade-off), not a measured retrieval-quality comparison against alternatives. That comparison is the natural next step if retrieval quality is ever questioned (see Consequences).

**Vector store: Postgres + pgvector (`HALFVEC`, HNSW, `halfvec_cosine_ops`).**
- One less system: Postgres is already the system of record for every other table (chat threads, traces, catalogs) via ADR-independent existing infra; adding a dedicated vector DB (Pinecone/Qdrant/OpenSearch) would mean a second persistence seam for no clear benefit at this project's scale.
- `HALFVEC` (fp16 storage) halves the index's memory/disk footprint vs. full `VECTOR` at 768 dims, at negligible recall cost for this corpus size — chosen over plain `VECTOR` for that reason alone.
- HNSW over IVFFlat: no training/build step blocking ingestion, and better recall/latency at the write-heavy, read-moderate pattern this project has (documents ingested continuously, queried per chat turn).

## Consequences

- Changing the embedding model's dimension is not an in-place migration: `EMBEDDING_DIM`/`RAG_EMBEDDING_DIM` are hardcoded across `storages/postgres/models.py` and the pgvector Alembic migrations in lockstep (`.claude/rules/architecture.md`) — a model swap to a different dimension means rebuilding the DB from a fresh volume and re-ingesting every document, not a schema `ALTER`.
- No retrieval-quality benchmark (MTEB or an own-query-document eval set, per `docs/ai.md`'s embedding-selection guidance) has been run against this choice — if retrieval quality is ever suspect, that comparison (not a model swap on intuition) is the right next step, and `evals/`'s existing golden-set + judge infrastructure is the reusable harness to run it with.
- `trust_remote_code=True` means a compromised or altered model repo could execute arbitrary code at load time — mitigated only by pinning an exact model name from a reputable org (`nomic-ai`), not by any sandboxing in this codebase.

## Amendment (2026-07-19): one backend, one model, no chains

Both embedding settings were `list[str]` chains (`rag_embedding_model_chain`, `embedding_model_chain`) and there were two selectable backends (in-process sentence-transformers and an Ollama server). Both the chains and the served backend are removed: the settings are now single strings (`rag_embedding_model`, `embedding_model`), `embed_text` takes a `model:` rather than a `model_chain:`, and `build_embeddings_model` rejects any provider but `huggingface_embed:`.

The reason is the same in both cases. A corpus is embedded **once, at ingest**, and every model — and every backend serving the same model — has its own vector space (Ollama returns quantized vectors, in-process returns fp32). A per-call fallback therefore embeds a *query* into a space the *index* was never built in. Nothing raises: cosine distance still returns numbers and results still come back ranked, just less relevant. The failure is invisible at exactly the layer that's hardest to observe, and it looks like ordinary retrieval noise in `just eval-retrieval`.

So there is nothing a second chain entry could correctly do, and no offload path for embeddings at all (TEI can't serve nomic — duplicate `max_position_embeddings`/`n_positions` in its config — which was the original reason Ollama was the offload target). Consequences accepted: changing `rag_embedding_model` requires re-ingesting the corpus, changing `embedding_model` requires `just sync-tools force=true`, and if the new model's dimension differs it also requires updating `RAG_EMBEDDING_DIM` + the pgvector migrations in lockstep and rebuilding the DB. That cost is now explicit rather than silently absorbed by a fallback.

Embedding runs in-process on CPU or GPU: torch picks MPS on a Mac (~18 ms/query) and CUDA on a GPU box, and CPU-only is ~40 ms/query — cheap enough that the reranker, not the embedder, is the pass that wants a GPU in production.
