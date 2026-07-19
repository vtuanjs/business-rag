"""Dense (embedding-similarity) search over `chunks`."""

from retrieval.embed import embed_query
from storages.interface import ChunkStore
from storages.postgres.models import Chunk


async def dense_search(
    query: str,
    *,
    chunk_store: ChunkStore,
    limit: int = 20,
    collection_id: str | None = None,
    document_ids: list[str] | None = None,
    principal_ids: list[tuple[str, str]] | None = None,
    embedding: list[float] | None = None,
) -> list[tuple[Chunk, float]]:
    """Ranks chunks by cosine distance to `query`'s embedding (lower = closer).
    Degrades to `[]` if the embedding model is unavailable — never raises.

    `embedding` lets a caller that already embedded `query` (see
    `retrieval.embed`) hand the vector in rather than pay a second forward
    pass; omitted, this embeds `query` itself. `document_ids` scopes to a
    pinned document set ("stay on document")."""
    if embedding is None:
        embedding = await embed_query(query)
    return await chunk_store.dense_search(
        embedding=embedding,
        limit=limit,
        collection_id=collection_id,
        document_ids=document_ids,
        principal_ids=principal_ids,
    )
