import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON, patchNoContent, postJSON, sendNoContent, uploadFile } from "../../../lib/api";
import type { DocumentFileListResponse, DocumentFileResponse } from "../../../lib/types";
import { IN_PROGRESS_STATUSES } from "./useDocumentUpload";

const IN_PROGRESS_POLL_MS = 3000;

// Drives the sub-document (file) drawer for one document: lists its files
// (`GET /documents/{id}/files`), adds files (`POST /files` per file then
// `POST /documents/{id}/files`), removes a file
// (`DELETE /documents/{id}/files/{fileId}`), and polls while any file is
// still PENDING/PROCESSING. `documentId === null` (drawer closed) is inert.
export function useDocumentFiles(documentId: string | null) {
  const [files, setFiles] = useState<DocumentFileResponse[]>([]);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    if (documentId === null) return [];
    const page = await getJSON<DocumentFileListResponse>(
      `/documents/${encodeURIComponent(documentId)}/files`,
    );
    setFiles(page.items);
    return page.items;
  }, [documentId]);

  useEffect(() => {
    setFiles([]);
    setError(null);
    if (documentId === null) return;
    setLoading(true);
    refresh()
      .catch((err) => setError(String((err as Error).message || err)))
      .finally(() => setLoading(false));
  }, [documentId, refresh]);

  useEffect(() => {
    const hasInProgress = files.some((file) => IN_PROGRESS_STATUSES.has(file.status));
    if (documentId === null || !hasInProgress) {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
      return;
    }
    if (pollRef.current) return;
    pollRef.current = setInterval(() => {
      refresh().catch(() => {
        // transient poll failure — next tick retries
      });
    }, IN_PROGRESS_POLL_MS);
    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [documentId, files, refresh]);

  async function addFiles(toUpload: File[]) {
    if (documentId === null || toUpload.length === 0) return false;
    setBusy(true);
    setError(null);
    try {
      const source_uris: string[] = [];
      for (const file of toUpload) {
        const { path } = await uploadFile("/files", file);
        source_uris.push(path);
      }
      await postJSON<DocumentFileListResponse>(
        `/documents/${encodeURIComponent(documentId)}/files`,
        { source_uris },
      );
      await refresh();
      return true;
    } catch (err) {
      setError(String((err as Error).message || err));
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function removeFile(fileId: string) {
    if (documentId === null) return;
    await sendNoContent(
      `/documents/${encodeURIComponent(documentId)}/files/${encodeURIComponent(fileId)}`,
      "DELETE",
    );
    await refresh();
  }

  async function renameFile(fileId: string, title: string) {
    if (documentId === null) return;
    await patchNoContent(
      `/documents/${encodeURIComponent(documentId)}/files/${encodeURIComponent(fileId)}`,
      { title },
    );
    await refresh();
  }

  return { files, loading, busy, error, addFiles, removeFile, renameFile, refresh };
}
