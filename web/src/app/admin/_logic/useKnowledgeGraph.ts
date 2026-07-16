import { useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { DocumentPage, DocumentResponse, KnowledgeGraphResponse } from "../../../lib/types";

const DOCUMENT_LIST_LIMIT = 100;

// Loads every READY document (for the picker) once on mount — mirrors
// useDocumentUpload's list fetch, but this tab only needs a picker, not
// upload/poll state.
export function useReadyDocuments() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    getJSON<DocumentPage>(`/documents?limit=${DOCUMENT_LIST_LIMIT}&offset=0`)
      .then((page) => {
        if (!cancelled) setDocuments(page.items.filter((doc) => doc.status === "READY"));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { documents, loading };
}

// Fetches the entity/relation graph for one document — single-fetch-on-id
// pattern, same shape as useToolDetail in useTools.ts.
export function useKnowledgeGraph(documentId: string | null) {
  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (documentId === null) {
      setGraph(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<KnowledgeGraphResponse>(`/documents/${documentId}/knowledge-graph`)
      .then((result) => {
        if (!cancelled) setGraph(result);
      })
      .catch((err) => {
        if (!cancelled) setError(String((err as Error).message || err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [documentId]);

  return { graph, loading, error };
}
