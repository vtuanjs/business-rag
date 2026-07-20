"""Sparse (Postgres full-text) search over `chunks`. Postgres-only — raises
`NotImplementedError` on any other dialect (no silent fallback); see
`storages.postgres.store.PostgresChunkStore.sparse_search`."""

from storages.interface import ChunkStore
from storages.postgres.models import Chunk


async def sparse_search(
    query: str,
    *,
    chunk_store: ChunkStore,
    limit: int = 20,
    collection_id: str | None = None,
    principal_ids: list[tuple[str, str]] | None = None,
    document_ids: list[str] | None = None,
) -> list[tuple[Chunk, float]]:
    return await chunk_store.sparse_search(
        query=query,
        limit=limit,
        collection_id=collection_id,
        principal_ids=principal_ids,
        document_ids=document_ids,
    )
