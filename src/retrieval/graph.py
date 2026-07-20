"""Graph-expanded retrieval over the knowledge graph (ADR 0017): embed the
query, match nearest entities, expand one hop over their relations (and, when
`cross_document` is on, across documents via same-name entity bridging), and
return the chunks those entities were extracted from. A third retrieval
channel alongside `retrieval.dense`/`retrieval.sparse`, fused into the same
RRF ranking — its value is recall on multi-hop questions, where the answer
lives in a chunk connected to the query's entities rather than lexically or
semantically similar to the query itself."""

from retrieval.embed import embed_query
from storages.interface import EntityStore
from storages.postgres.models import Chunk


async def graph_search(
    query: str,
    *,
    entity_store: EntityStore,
    entity_limit: int = 10,
    hops: int = 1,
    chunk_limit: int = 20,
    cross_document: bool = True,
    fuzzy: bool = False,
    fuzzy_threshold: float = 0.85,
    collection_id: str | None = None,
    document_ids: list[str] | None = None,
    principal_ids: list[tuple[str, str]] | None = None,
    embedding: list[float] | None = None,
) -> list[tuple[Chunk, float]]:
    """Runs the graph traversal from `query`'s embedding. Degrades to `[]` if
    the embedding model is unavailable — never raises (same contract as
    `retrieval.dense.dense_search`).

    `embedding` lets a caller that already embedded `query` hand the vector in
    rather than pay a second forward pass; omitted, this embeds `query` itself.
    `document_ids` scopes the seed entities to a pinned document set ("stay on
    document")."""
    if embedding is None:
        embedding = await embed_query(query)
    return await entity_store.graph_search(
        embedding=embedding,
        entity_limit=entity_limit,
        hops=hops,
        chunk_limit=chunk_limit,
        cross_document=cross_document,
        fuzzy=fuzzy,
        fuzzy_threshold=fuzzy_threshold,
        collection_id=collection_id,
        document_ids=document_ids,
        principal_ids=principal_ids,
    )
