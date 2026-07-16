import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { IngestionTraceResponse } from "../../../lib/types";

// Loads a document's latest ingestion trace (job status + its OTel session,
// if any) for the ingestion-trace drawer. `documentId` is nullable so a
// caller can call this unconditionally without fetching until a document is
// actually selected.
export function useIngestionTrace(documentId: string | null) {
  const [trace, setTrace] = useState<IngestionTraceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!documentId) {
      setTrace(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setTrace(await getJSON<IngestionTraceResponse>(`/admin/documents/${documentId}/ingestion-trace`));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [documentId]);

  useEffect(() => {
    load();
  }, [load]);

  return { trace, loading, error, reload: load };
}
