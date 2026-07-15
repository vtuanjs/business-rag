// Backend origin the browser calls directly. Empty ("") means same-origin
// (local dev via the Vite proxy in vite.config.ts, or any deployment where
// something in front of both serves them from one origin) — set
// VITE_API_URL to call a backend on a different origin/port instead (see
// web/.env.production, used by the production Docker build).
export const API_BASE_URL = import.meta.env.VITE_API_URL || "";

export function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}
