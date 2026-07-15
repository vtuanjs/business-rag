import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { CriterionInfo } from "../../../lib/types";

// Loads the synced per-criterion metadata (description, kind, threshold) —
// backs both the Criteria list page and the case detail drawer's
// explanation of a criterion tag.
export function useCriteria() {
  const [criteria, setCriteria] = useState<CriterionInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setCriteria(await getJSON<CriterionInfo[]>("/admin/evals/criteria"));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return { criteria, loading, error, reload: load };
}
