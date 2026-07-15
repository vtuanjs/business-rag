import { useCallback, useEffect, useState } from "react";
import { getJSON, sendNoContent } from "../../../lib/api";
import type { CircuitBreakerListResponse, CircuitBreakerSummary } from "../../../lib/types";

// Loads the gateway's per-model circuit breaker state for the AI Gateway
// tab's Circuit Breakers panel (ai_tutor.api.admin's
// GET/POST /admin/ai-gateway/circuit-breakers*) and exposes a resetBreaker
// action (Force Close) — the set of models is small and bounded (one per
// configured chain), so this is unpaginated, reloaded in full each time.
export function useCircuitBreakers() {
  const [items, setItems] = useState<CircuitBreakerSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [resettingModelId, setResettingModelId] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await getJSON<CircuitBreakerListResponse>(
        "/admin/ai-gateway/circuit-breakers"
      );
      setItems(response.items);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function resetBreaker(modelId: string) {
    setResettingModelId(modelId);
    try {
      await sendNoContent(
        `/admin/ai-gateway/circuit-breakers/${encodeURIComponent(modelId)}/reset`,
        "POST"
      );
      await load();
    } catch (err) {
      setError(String(err));
    } finally {
      setResettingModelId(null);
    }
  }

  return { items, loading, error, resettingModelId, resetBreaker, reload: load };
}
