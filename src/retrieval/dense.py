"""Dense (embedding-similarity) search over `chunks`."""

from ai_gateway.embeddings import embed_text
from settings import get_settings
from storages.interface import ChunkStore
from storages.postgres.models import Chunk


async def dense_search(
    query: str,
    *,
    chunk_store: ChunkStore,
    limit: int = 20,
    collection_id: str | None = None,
    principal_ids: list[tuple[str, str]] | None = None,
) -> list[tuple[Chunk, float]]:
    """Embeds `query` and ranks chunks by cosine distance (lower = closer).
    Degrades to `[]` if the embedding model is unavailable — never raises."""
    embedding = await embed_text(
        query, model_chain=get_settings().rag_embedding_model_chain, is_query=True
    )
    return await chunk_store.dense_search(
        embedding=embedding,
        limit=limit,
        collection_id=collection_id,
        principal_ids=principal_ids,
    )
