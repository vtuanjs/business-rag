import { useEffect, useState } from "react";
import { getJSON, patchJSON, postJSON } from "../../../lib/api";
import type {
  CreateEntityAliasResponse,
  DocumentPage,
  DocumentResponse,
  EntityResponse,
  EntitySearchResponse,
  KnowledgeGraphResponse,
} from "../../../lib/types";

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
  const [reloadToken, setReloadToken] = useState(0);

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
  }, [documentId, reloadToken]);

  return { graph, loading, error, reload: () => setReloadToken((t) => t + 1) };
}

// `PATCH /admin/entities/{id}` — immediate, but wiped by the next
// re-ingestion of the entity's document (same caveat as editing a chunk).
export async function updateEntityDescription(
  entityId: string,
  description: string
): Promise<EntityResponse> {
  return patchJSON<EntityResponse>(`/admin/entities/${entityId}`, {
    description: description || null,
  });
}

// `GET /admin/entities/search` — corpus-wide, case-insensitive lookup, for
// picking a merge target that isn't in the document currently open.
export async function searchEntities(query: string): Promise<EntityResponse[]> {
  const result = await getJSON<EntitySearchResponse>(
    `/admin/entities/search?q=${encodeURIComponent(query)}&limit=20`
  );
  return result.items;
}

// `POST /admin/entity-aliases` — records `from` as the same real-world
// entity as `into`, immediately renaming/re-embedding every already-
// persisted match across every document, and consulted by every future
// ingestion run so a re-sync never reintroduces the duplicate.
export async function mergeEntityInto(
  from: { name: string; type: string },
  into: { name: string; type: string }
): Promise<CreateEntityAliasResponse> {
  return postJSON<CreateEntityAliasResponse>("/admin/entity-aliases", {
    alias_name: from.name,
    alias_type: from.type,
    canonical_name: into.name,
    canonical_type: into.type,
  });
}
