"""Hybrid document retrieval: dense (embedding) + sparse (full-text) search,
fused by reciprocal rank, reranked by a cross-encoder. Consumed by
`tools.documents.search`'s `search_documents` tool — the sole caller, so
each stage is a small standalone function rather than a class."""
