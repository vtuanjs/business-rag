"""`just ingest <path>` — one-shot CLI to ingest a local file, for local
development/testing without going through the `/documents` API."""

import argparse
import asyncio
import logging
import sys

from ai_gateway.embeddings import prewarm_embeddings
from ingestion.jobs import create_and_run_tracked_sync
from storages.postgres.models import IngestionJobState
from storages.postgres.session import new_session_factory
from storages.postgres.store import (
    PostgresChunkArtifactStore,
    PostgresChunkStore,
    PostgresDocumentFileStore,
    PostgresDocumentStore,
    PostgresEntityStore,
    PostgresFigureStore,
    PostgresIngestionJobStore,
)
from storages.providers import get_object_store

logger = logging.getLogger(__name__)


async def _main(path: str, *, title: str | None, collection_id: str | None) -> int:
    if not await prewarm_embeddings():
        logger.error(
            "embedding model failed to load — install dependencies and check "
            "RAG_EMBEDDING_MODEL before ingesting"
        )
        return 1

    object_store = await get_object_store()
    async with new_session_factory()() as session:
        document, jobs = await create_and_run_tracked_sync(
            source_uris=[path],
            title=title,
            collection_id=collection_id,
            document_store=PostgresDocumentStore(session),
            document_file_store=PostgresDocumentFileStore(session),
            chunk_store=PostgresChunkStore(session),
            figure_store=PostgresFigureStore(session),
            entity_store=PostgresEntityStore(session),
            object_store=object_store,
            ingestion_job_store=PostgresIngestionJobStore(session),
            chunk_artifact_store=PostgresChunkArtifactStore(session),
        )
    job = jobs[0]
    if job.state == IngestionJobState.DONE:
        logger.info("ingested %r as document %s", path, document.id)
        return 0
    logger.error("ingestion failed for %r: %s", path, job.error)
    return 1


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Ingest a local document into the knowledge base.")
    parser.add_argument("path", help="Path to the file to ingest (e.g. a local PDF).")
    parser.add_argument("--title", default=None)
    parser.add_argument("--collection", dest="collection_id", default=None)
    args = parser.parse_args()
    sys.exit(asyncio.run(_main(args.path, title=args.title, collection_id=args.collection_id)))


if __name__ == "__main__":
    main()
