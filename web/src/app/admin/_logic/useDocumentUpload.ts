import { useState } from "react";
import { postJSON, uploadFile } from "../../../lib/api";
import type { DocumentResponse } from "../../../lib/types";

// Uploads a document (`POST /files`) then registers it for ingestion
// (`POST /documents`, body: `{source_uri, title?}` where `source_uri` is the
// `/files/<key>` path just returned) — same upload-then-reference two-step
// the chat image attachment already uses (ADR 0005), just for a document
// content type instead of an image.
//
// `POST /documents` queues the parse/chunk/embed pipeline as a FastAPI
// background task and returns the `Document` row synchronously with
// `status: "PENDING"` — it does NOT return the ingestion job id, and there is
// currently no `GET /documents` (list) or `GET /documents/{id}` (detail)
// route to re-fetch a document's status afterward. So this hook can only
// ever show the status from the moment of that first response; it cannot
// poll for completion. `GET /ingestion-jobs/{id}` exists but is unreachable
// from here without a job id. Keeping the list in local state (not
// persisted/refetched) is deliberate — there's nothing server-side to sync
// it against yet.
export function useDocumentUpload() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function upload(file: File, title: string | null) {
    setUploading(true);
    setError(null);
    try {
      const { path } = await uploadFile("/files", file);
      const document = await postJSON<DocumentResponse>("/documents", {
        source_uri: path,
        title: title || null,
      });
      setDocuments((prev) => [document, ...prev]);
      return document;
    } catch (err) {
      setError(String((err as Error).message || err));
      return null;
    } finally {
      setUploading(false);
    }
  }

  return { documents, uploading, error, upload };
}
