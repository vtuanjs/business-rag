import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { DashboardRange, DashboardStatsResponse } from "../../../lib/types";

// Loads chart 1 (daily totals) + chart 2 (per-model breakdown) for the
// /admin Dashboard tab, re-fetching whenever the selected range changes.
// Mirrors the backend's range query param contract (ai_tutor.api.admin.get_dashboard_stats).
export function useDashboardStats() {
  const [range, setRange] = useState<DashboardRange>("7d");
  const [data, setData] = useState<DashboardStatsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await getJSON<DashboardStatsResponse>(`/admin/stats?range=${range}`);
      setData(response);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [range]);

  useEffect(() => {
    load();
  }, [load]);

  return { range, setRange, data, loading, error, reload: load };
}
