"""Wraps Docling's `HybridChunker` (structure/tokenizer-aware — never splits
a table row or orphans a heading) with a hand-rolled ~15% overlap post-pass
(`HybridChunker` has no native overlap), skipped across any boundary
touching a table chunk. Tokenizer matches the embedding model
(`nomic-ai/nomic-embed-text-v1.5`) so the token budget is the actual
embed-time token count."""

from dataclasses import dataclass, field

from ingestion.parse import ParsedDocument
from observability.otel import observe
from storages.postgres.models import SpanKind

DEFAULT_MAX_TOKENS = 512
DEFAULT_OVERLAP_RATIO = 0.15
_TOKENIZER_MODEL = "nomic-ai/nomic-embed-text-v1.5"


@dataclass
class ChunkRecord:
    ordinal: int
    text: str
    page_no: int | None = None
    section_path: str | None = None
    context_header: str | None = None
    # Doc2Query text (ingestion.expand): predicted questions + synonyms folded
    # into the embed input and full-text index only, never shown/reranked.
    expansion: str | None = None
    figure_key: str | None = None
    _is_table: bool = field(default=False, repr=False)


def _prepend_overlap(text: str, previous_text: str, overlap_ratio: float) -> str:
    words = previous_text.split()
    if not words:
        return text
    take = max(1, int(len(words) * overlap_ratio))
    overlap = " ".join(words[-take:])
    return f"{overlap} {text}"


@observe("ingestion.chunk", kind=SpanKind.FLOW_METHOD)
def chunk_document(
    parsed: ParsedDocument,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> list[ChunkRecord]:
    """Deferred `docling`/`transformers` import — see `ingestion.parse`'s
    docstring for why."""
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(_TOKENIZER_MODEL), max_tokens=max_tokens
    )
    chunker = HybridChunker(tokenizer=tokenizer)

    records: list[ChunkRecord] = []
    previous_text = ""
    previous_was_table = False
    for i, chunk in enumerate(chunker.chunk(parsed._docling_result.document)):
        text = chunker.contextualize(chunk)
        meta = getattr(chunk, "meta", None)
        page_no = None
        section_path = None
        is_table = False
        if meta is not None:
            doc_items = getattr(meta, "doc_items", None) or []
            if doc_items and doc_items[0].prov:
                page_no = doc_items[0].prov[0].page_no
            is_table = any(type(item).__name__ == "TableItem" for item in doc_items)
            headings = getattr(meta, "headings", None)
            if headings:
                section_path = " / ".join(headings)

        final_text = text
        if i > 0 and overlap_ratio > 0 and not is_table and not previous_was_table:
            final_text = _prepend_overlap(text, previous_text, overlap_ratio)

        records.append(
            ChunkRecord(
                ordinal=i,
                text=final_text,
                page_no=page_no,
                section_path=section_path,
                _is_table=is_table,
            )
        )
        previous_text = text
        previous_was_table = is_table
    return records
