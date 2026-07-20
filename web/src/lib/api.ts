// Authenticated client for /chat/*, /documents, /ingestion-jobs/*, and
// /files/* (and /health, which ignores the header).
// Every call attaches the current access token; a 401 triggers exactly one
// refresh-and-retry via lib/auth.ts before giving up and forcing a re-login.
import { apiUrl } from "./config";
import { getToken, handleSessionExpired, refreshAccessToken } from "./auth";

function withAuthHeaders(options: RequestInit, token: string | null): RequestInit {
  const headers = { ...(options.headers || {}) };
  if (token) (headers as Record<string, string>).Authorization = `Bearer ${token}`;
  return { ...options, headers, credentials: "include" };
}

// Carries the HTTP status so callers can branch on it (e.g. a 404 for a
// stored-but-deleted thread is a clean reset, not an error to surface).
export class ApiError extends Error {
  constructor(readonly status: number, message?: string) {
    super(message ?? `HTTP ${status}`);
    this.name = "ApiError";
  }
}

async function authedFetch(url: string, options: RequestInit = {}): Promise<Response> {
  const fullUrl = apiUrl(url);
  let res = await fetch(fullUrl, withAuthHeaders(options, getToken()));
  if (res.status !== 401) return res;

  let token: string;
  try {
    token = await refreshAccessToken();
  } catch {
    handleSessionExpired();
    throw new Error("Session expired");
  }

  res = await fetch(fullUrl, withAuthHeaders(options, token));
  if (res.status === 401) {
    handleSessionExpired();
    throw new Error("Session expired");
  }
  return res;
}

export async function getJSON<T>(url: string): Promise<T> {
  const res = await authedFetch(url);
  if (!res.ok) throw new ApiError(res.status);
  return res.json();
}

export async function postJSON<T>(url: string, body: unknown): Promise<T> {
  const res = await authedFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// For no-body POST/DELETE endpoints that reply 204 (e.g. thread pin/unpin)
// — no JSON response to parse, unlike postJSON.
export async function sendNoContent(url: string, method: "POST" | "DELETE"): Promise<void> {
  const res = await authedFetch(url, { method });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
}

// For a PATCH endpoint that reads a JSON body and returns the updated
// resource (e.g. admin escalation update) — parses the response, unlike
// patchNoContent below.
export async function patchJSON<T>(url: string, body: unknown): Promise<T> {
  const res = await authedFetch(url, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// For a PATCH endpoint that reads a JSON body but replies 204 (e.g. thread
// rename) — no response to parse, unlike postJSON.
export async function patchNoContent(url: string, body: unknown): Promise<void> {
  const res = await authedFetch(url, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
}

interface UploadResponse {
  path: string;
}

// Uploads a File/Blob as multipart form data — no explicit Content-Type, the
// browser sets the multipart boundary itself. Same auth/401-retry behavior
// as getJSON/postJSON since it goes through authedFetch too.
export async function uploadFile(url: string, file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await authedFetch(url, { method: "POST", body: formData });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// Posts an arbitrary FormData body (e.g. a dataset import: file + name +
// description fields) — same auth/401-retry/error-detail shape as
// postJSON, but for multipart bodies uploadFile's fixed { file } shape
// doesn't cover.
export async function postFormData<T>(url: string, formData: FormData): Promise<T> {
  const res = await authedFetch(url, { method: "POST", body: formData });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// Downloads an authenticated file response (e.g. dataset export) and
// triggers a browser save, reading the filename off Content-Disposition
// when present.
export async function downloadFile(url: string, fallbackFilename: string): Promise<void> {
  const res = await authedFetch(url);
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `HTTP ${res.status}`);
  }
  const disposition = res.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename="?([^"]+)"?/);
  const filename = match ? match[1] : fallbackFilename;
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(objectUrl);
}

// Fetches an authenticated resource (e.g. /files/{key}) and returns a
// local blob URL — plain <img src> can't carry our Bearer header, so
// Markdown.tsx swaps attached-image tags to this instead of the raw path.
// Caller must URL.revokeObjectURL it when done.
export async function fetchBlobUrl(url: string): Promise<string> {
  const res = await authedFetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export interface ChatStreamBody {
  message: string;
  thread_id: string | null;
  image_path: string | null;
  document_ids: string[] | null;
}

export type ChatStreamEventHandler = (event: string, data: string) => void;

// Consumes an SSE response from /chat/stream, invoking `onEvent(event,
// data)` per frame. sse-starlette emits CRLF frame separators.
export async function streamChat(
  body: ChatStreamBody,
  onEvent: ChatStreamEventHandler
): Promise<void> {
  const res = await authedFetch("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);

  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
    const frames = buffer.split("\n\n");
    buffer = frames.pop()!;
    for (const frame of frames) {
      let event = "message";
      const dataLines: string[] = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
      }
      onEvent(event, dataLines.join("\n"));
    }
  }
}
