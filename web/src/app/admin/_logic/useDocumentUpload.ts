import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON, patchNoContent, postJSON, sendNoContent, uploadFile } from "../../../lib/api";
import type { DocumentPage, DocumentResponse } from "../../../lib/types";

const DOCUMENT_LIST_LIMIT = 20;
const IN_PROGRESS_POLL_MS = 3000;
const IN_PROGRESS_STATUSES = new Set(["PENDING", "PROCESSING"]);

// Lists documents (`GET /documents`), uploads a document (`POST /files` then
// `POST /documents`, body: `{source_uri, title?}` where `source_uri` is the
// `/files/<key>` path just returned — same upload-then-reference two-step
// the chat image attachment already uses, ADR 0005), and polls `GET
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

  async function upload(file: File, title: string | null) {
    setUploading(true);
    setError(null);
    try {
      const { path } = await uploadFile("/files", file);
      const document = await postJSON<DocumentResponse>("/documents", {
        source_uri: path,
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
