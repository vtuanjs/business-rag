// Bare fetch wrappers with no auth awareness — used directly by lib/auth.ts
// for the /auth/* endpoints themselves (login/refresh/logout can't depend on
// the authenticated client in lib/api.ts, which depends on this module for
// its retry-after-401 fallback). `credentials: "include"` is required on
// every call so the browser sends/receives the HttpOnly refresh-token cookie.

import { apiUrl } from "./config";

export class HttpError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function parseErrorMessage(res: Response): Promise<string> {
  const detail = await res.json().catch(() => null);
  return detail?.detail || `HTTP ${res.status}`;
}

export async function rawGet<T>(url: string, headers?: HeadersInit): Promise<T | null> {
  const res = await fetch(apiUrl(url), { headers, credentials: "include" });
  if (!res.ok) throw new HttpError(res.status, await parseErrorMessage(res));
  return res.status === 204 ? null : res.json();
}

export async function rawPost<T>(
  url: string,
  body?: unknown,
  headers?: HeadersInit
): Promise<T | null> {
  const res = await fetch(apiUrl(url), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: body !== undefined ? JSON.stringify(body) : undefined,
    credentials: "include",
  });
  if (!res.ok) throw new HttpError(res.status, await parseErrorMessage(res));
  return res.status === 204 ? null : res.json();
}
