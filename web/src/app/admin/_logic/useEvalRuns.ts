import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalRunPage, EvalRunSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads a page of eval runs for the /admin Runs list. Mirrors the backend's
// limit/offset + has_more contract (ai_tutor.api.admin.list_eval_runs).
export function useEvalRuns() {
  const [items, setItems] = useState<EvalRunSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    try {
      const page = await getJSON<EvalRunPage>(`/admin/evals/runs?${params.toString()}`);
      setItems(page.items);
      setHasMore(page.has_more);
      setTotal(page.total);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [offset]);

  useEffect(() => {
    load();
  }, [load]);

  return {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}
