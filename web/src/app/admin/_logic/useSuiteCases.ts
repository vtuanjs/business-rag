import { useCallback, useEffect, useState } from "react";
import type { EvalCaseSummary } from "../../../lib/types";
import { fetchSuiteCases } from "./useEvalSuites";

// Loads every synced case within one suite, for the dataset detail page's
// case list (`/admin/datasets/:suiteId`).
export function useSuiteCases(suiteId: string | null) {
  const [cases, setCases] = useState<EvalCaseSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!suiteId) {
      setCases([]);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setCases(await fetchSuiteCases(suiteId));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [suiteId]);

  useEffect(() => {
    load();
  }, [load]);

  return { cases, loading, error, reload: load };
}
