# Architecture Decision Records

The "why" behind non-obvious design choices — the rationale that used to bloat `CLAUDE.md`. CLAUDE.md and the code stay focused on *what* the system does and *how* to work in it; these records explain *why it's shaped this way*, so a change doesn't silently undo a deliberate trade-off.

Read the relevant record before reworking the area it covers.

- [0001 — Provider fallback ordering](0001-provider-fallback-ordering.md)
- [0002 — Two-layer exemplar-based tool routing](0002-two-layer-exemplar-tool-routing.md)
- [0003 — Escalation: audit trail vs. semantic cache split](0003-escalation-audit-vs-cache-split.md)
- [0004 — Standalone packages & enforced import direction](0004-standalone-packages-import-direction.md)
- [0005 — Uploaded images stored as paths, not bytes](0005-uploaded-images-path-not-bytes.md)
- [0006 — Two caches: exact-match vs. semantic](0006-caching-exact-vs-semantic.md)
- [0007 — Auth: refresh-token rotation & 404-not-403](0007-auth-refresh-rotation-existence-hiding.md)
- [0008 — In-app observability on OpenTelemetry, not Langfuse](0008-observability-in-app-otel-not-langfuse.md)
- [0009 — Prompt text moved to `data/prompts/*.yaml`, mirrored (not sourced) from Postgres](0009-file-based-prompt-catalog.md)
- [0010 — Trace partitioning & archival](0010-trace-partitioning-and-archival.md)
- [0011 — Curated business-data tool: parameterized views, not free-form SQL](0011-curated-business-data-tool.md)
- [0012 — RAG embedding model & vector store](0012-rag-embedding-model-and-vector-store.md)
- [0013 — Document ACL](0013-document-acl-decision-pending.md)
- [0014 — Online experiments: A/B tests and canary rollouts](0014-online-experiments-ab-and-canary.md)
- [0015 — Feedback → training-data → fine-tuning pipeline](0015-feedback-to-finetuning-pipeline.md)
- [0016 — Drift detection](0016-drift-detection.md)
- [0017 — Knowledge-graph retrieval (GraphRAG)](0017-graph-retrieval.md)
- [0018 — Retrieval quality: query transformation, confidence gating, retrieval eval](0018-retrieval-quality-query-transformation-confidence-eval.md)
- [0019 — Knowledge-base maintenance: staleness and supersession](0019-knowledge-base-maintenance-staleness-and-supersession.md)
- [0020 — Hatchet orchestration replaces Celery; chat back-pressure](0020-hatchet-orchestration-replaces-celery.md)
- [0021 — App DB keeps usage + scores; Jaeger owns span waterfalls](0021-app-db-keeps-usage-and-scores-jaeger-owns-spans.md) (supersedes 0010)
- [0022 — Document expansion (Doc2Query) at ingestion](0022-document-expansion-doc2query.md)
- [0023 — Incremental re-ingestion: a content-addressed chunk-artifact cache](0023-incremental-ingestion-chunk-artifact-cache.md)
