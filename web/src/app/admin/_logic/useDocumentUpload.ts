import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON, patchNoContent, postJSON, sendNoContent, uploadFile } from "../../../lib/api";
import type { DocumentPage, DocumentResponse } from "../../../lib/types";

export const IN_PROGRESS_STATUSES = new Set(["PENDING", "PROCESSING"]);

const DOCUMENT_LIST_LIMIT = 20;
const IN_PROGRESS_POLL_MS = 3000;

// Lists documents (`GET /documents`), uploads a document (`POST /files` per
// file then `POST /documents` with `{source_uris, title?}` — same
// upload-then-reference step the chat image attachment already uses, ADR
// 0005, but a document is a container of one or more files), and polls `GET
// /documents` while any row is still PENDING/PROCESSING so status updates
// show up without a manual refresh.
export function useDocumentUpload() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    const page = await getJSON<DocumentPage>(`/documents?limit=${DOCUMENT_LIST_LIMIT}&offset=0`);
    setDocuments(page.items);
    return page.items;
  }, []);

  useEffect(() => {
    setLoading(true);
    refresh()
      .catch((err) => setError(String((err as Error).message || err)))
      .finally(() => setLoading(false));
  }, [refresh]);

  useEffect(() => {
    const hasInProgress = documents.some((doc) => IN_PROGRESS_STATUSES.has(doc.status));
    if (!hasInProgress) {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
      return;
    }
    if (pollRef.current) return;
    pollRef.current = setInterval(() => {
      refresh().catch(() => {
        // transient poll failure — next tick retries, no need to surface an error
      });
    }, IN_PROGRESS_POLL_MS);
    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [documents, refresh]);

  async function upload(files: File[], title: string | null) {
    setUploading(true);
    setError(null);
    try {
      const source_uris: string[] = [];
      for (const file of files) {
        const { path } = await uploadFile("/files", file);
        source_uris.push(path);
      }
      const document = await postJSON<DocumentResponse>("/documents", {
        source_uris,
        title: title || null,
      });
      await refresh();
      return document;
    } catch (err) {
      setError(String((err as Error).message || err));
      return null;
    } finally {
      setUploading(false);
    }
  }

  async function remove(documentId: string) {
    await sendNoContent(`/documents/${encodeURIComponent(documentId)}`, "DELETE");
    await refresh();
  }

  async function rename(documentId: string, title: string) {
    await patchNoContent(`/documents/${encodeURIComponent(documentId)}`, { title });
    await refresh();
  }

  return { documents, loading, uploading, error, upload, remove, rename, refresh };
}
