"""Document ingestion pipeline: parse -> chunk -> enrich -> embed+upsert
(`sync.sync_document`), plus figure extraction/captioning. `docling`/
`rapidocr-onnxruntime` do the heavy lifting; imports of those are deferred to
point-of-use (same convention as `ai_gateway.embeddings`) so this package
stays importable even before `uv sync` pulls those weights in."""
