import { useState } from "react";
import { uploadFile } from "../lib/api";

export interface ImageAttachment {
  previewUrl: string | null;
  path: string | null;
  uploading: boolean;
  error: string | null;
  attach: (file: File | null | undefined) => Promise<void>;
  clear: () => void;
}

// Tracks a single pending image attachment for the next chat message, hint,
// or solution request: uploads immediately on select/paste (so submit
// doesn't wait on it), keeps a local blob URL for an instant preview, and
// holds the server-returned path (POST /files) to send alongside the
// request.
export function useImageAttachment(): ImageAttachment {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [path, setPath] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function attach(file: File | null | undefined) {
    if (!file) return;
    setError(null);
    setPreviewUrl(URL.createObjectURL(file));
    setUploading(true);
    try {
      const { path: uploadedPath } = await uploadFile("/files", file);
      setPath(uploadedPath);
    } catch (err) {
      setError(String(err));
      clear();
    } finally {
      setUploading(false);
    }
  }

  function clear() {
    setPreviewUrl(null);
    setPath(null);
  }

  return { previewUrl, path, uploading, error, attach, clear };
}
