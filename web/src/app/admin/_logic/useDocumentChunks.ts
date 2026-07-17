import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { ChunkPage, ChunkResponse } from "../../../lib/types";

export const CHUNK_PAGE_SIZE = 25;

// Drives the read-only chunk inspector for one document
// (`GET /admin/documents/{id}/chunks`): what the chunker actually produced,
// the context header the enrich pass wrote, and whether each chunk embedded.
// `documentId === null` (drawer closed) is inert, mirroring useDocumentFiles.
//
// Read-only by design (ADR 0019) — a chunk is derived from its file and is
// recreated wholesale on every re-ingest, so there is no edit path here.
export function useDocumentChunks(documentId: string | null) {
  const [chunks, setChunks] = useState<ChunkResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    if (documentId === null) return;
    const params = new URLSearchParams({
      limit: String(CHUNK_PAGE_SIZE),
      offset: String((page - 1) * CHUNK_PAGE_SIZE),
    });
    const result = await getJSON<ChunkPage>(
      `/admin/documents/${encodeURIComponent(documentId)}/chunks?${params}`,
    );
    setChunks(result.items);
    setTotal(result.total);
  }, [documentId, page]);

  useEffect(() => {
    setPage(1);
  }, [documentId]);

  useEffect(() => {
    setChunks([]);
    setError(null);
    if (documentId === null) return;
    setLoading(true);
    refresh()
      .catch((err) => setError(String((err as Error).message || err)))
      .finally(() => setLoading(false));
  }, [documentId, refresh]);

  return { chunks, total, page, setPage, loading, error };
}
