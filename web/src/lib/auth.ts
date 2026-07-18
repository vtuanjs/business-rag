// Auth store: holds the short-lived access token (in memory + localStorage,
// so an open tab survives a reload) and the current-user session state, and
// exposes it to React via the useSyncExternalStore-friendly subscribe/get
// pair in hooks/useAuth.ts. The long-lived refresh token never touches JS —
// it's an HttpOnly cookie the browser attaches automatically to /auth/refresh
// and /auth/logout (see src/auth/router.py).

import { HttpError, rawGet, rawPost } from "./http";
import type { AuthState, User } from "./types";

interface TokenResponse {
  access_token: string;
  token_type: string;
}

const TOKEN_KEY = "business_rag_access_token";

let accessToken: string | null = localStorage.getItem(TOKEN_KEY);
let state: AuthState = { status: "loading", user: null };
const listeners = new Set<() => void>();

function setToken(token: string | null) {
  accessToken = token;
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function setState(patch: Partial<AuthState>) {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
}

export function getToken(): string | null {
  return accessToken;
}

export function getAuthState(): AuthState {
  return state;
}

export function subscribeAuth(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

async function loadCurrentUser() {
  const user = await rawGet<User>("/auth/me", { Authorization: `Bearer ${accessToken}` });
  setState({ status: "authenticated", user });
}

// Exchanges the refresh-token cookie for a fresh access token. Coalesces
// concurrent callers (e.g. several /chat/* calls 401ing at once) into a
// single network request instead of racing separate refreshes.
let refreshPromise: Promise<string> | null = null;
export function refreshAccessToken(): Promise<string> {
  if (!refreshPromise) {
    refreshPromise = rawPost<TokenResponse>("/auth/refresh")
      .then((data) => {
        setToken(data!.access_token);
        return data!.access_token;
      })
      .finally(() => {
        refreshPromise = null;
      });
  }
  return refreshPromise;
}

// Runs once at app boot: the access token is short-lived (30 min default)
// and not worth trusting after a reload, so always mint a fresh one from the
// refresh cookie before loading the profile.
export async function initAuth() {
  try {
    await refreshAccessToken();
    await loadCurrentUser();
  } catch {
    setToken(null);
    setState({ status: "unauthenticated", user: null });
  }
}

export async function login(email: string, password: string) {
  const data = await rawPost<TokenResponse>("/auth/login", { email, password });
  setToken(data!.access_token);
  await loadCurrentUser();
}

export async function logout() {
  try {
    await rawPost("/auth/logout");
  } catch {
    // best-effort; local session is cleared regardless
  }
  setToken(null);
  setState({ status: "unauthenticated", user: null });
}

// Called by lib/api.ts when a /chat/* call still 401s after a refresh
// attempt — the refresh token itself is gone/expired, so drop back to
// logged-out state and let the route guard redirect to /login.
export function handleSessionExpired() {
  setToken(null);
  setState({ status: "unauthenticated", user: null });
}

export { HttpError };
