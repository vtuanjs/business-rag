"""The one place a retrieval query is turned into a vector.

Both the dense and graph channels search on the *same* query embedding, and the
embedding model serializes per process (`ai_gateway.embeddings._MODEL_LOCKS`),
so letting each channel embed independently costs a second forward pass that
can't even overlap with the first. `retrieval.pipeline` embeds once through
here and passes the vector into both; the channels keep their own embed as a
fallback so they stay callable standalone.
"""

from ai_gateway.embeddings import embed_text
from settings import get_settings


async def embed_query(query: str) -> list[float] | None:
    """Embed a search query in the RAG embedding space. Returns `None` — never
    raises — when no embedding model is available, which every channel treats
    as an empty result rather than an error."""
    return await embed_text(
        query, model_chain=get_settings().rag_embedding_model_chain, is_query=True
    )
