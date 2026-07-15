import { useSyncExternalStore } from "react";
import { getAuthState, subscribeAuth } from "../lib/auth";
import type { AuthState } from "../lib/types";

// Thin React binding over lib/auth.ts's external store — `status` is one of
// "loading" | "authenticated" | "unauthenticated".
export function useAuth(): AuthState {
  return useSyncExternalStore(subscribeAuth, getAuthState);
}
