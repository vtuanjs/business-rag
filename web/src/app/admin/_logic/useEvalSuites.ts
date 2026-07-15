import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalCaseSummary, EvalModelsResponse, EvalSuiteSummary } from "../../../lib/types";

// Loads the synced eval suites (`just sync-evals`) and the selectable model
// ids for the Evaluate tab's suite/model pickers.
export function useEvalSuites() {
  const [suites, setSuites] = useState<EvalSuiteSummary[]>([]);
  const [models, setModels] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [suitesResult, modelsResult] = await Promise.all([
        getJSON<EvalSuiteSummary[]>("/admin/evals/suites"),
        getJSON<EvalModelsResponse>("/admin/evals/models"),
      ]);
      setSuites(suitesResult);
      setModels(modelsResult.models);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return { suites, models, loading, error, reload: load };
}

export async function fetchSuiteCases(suiteId: string): Promise<EvalCaseSummary[]> {
  return getJSON<EvalCaseSummary[]>(`/admin/evals/suites/${suiteId}/cases`);
}
