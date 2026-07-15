import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EscalationPage, EscalationStatus, EscalationSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

interface Filters {
  status: EscalationStatus | null;
  source: string | null;
}

// Loads a page of escalations for the /admin list, re-fetching whenever the
// status/source filters or the page offset change. Mirrors the backend's
// limit/offset + has_more contract (ai_tutor.api.admin.list_escalations).
export function useEscalations() {
  const [items, setItems] = useState<EscalationSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [filters, setFilters] = useState<Filters>({ status: null, source: null });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (filters.status) params.set("status", filters.status);
    if (filters.source) params.set("source", filters.source);
    try {
      const page = await getJSON<EscalationPage>(`/admin/escalations?${params.toString()}`);
      setItems(page.items);
      setHasMore(page.has_more);
      setTotal(page.total);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [offset, filters]);

  useEffect(() => {
    load();
  }, [load]);

  function setStatusFilter(status: EscalationStatus | null) {
    setOffset(0);
    setFilters((f) => ({ ...f, status }));
  }

  function setSourceFilter(source: string | null) {
    setOffset(0);
    setFilters((f) => ({ ...f, source }));
  }

  return {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    filters,
    setStatusFilter,
    setSourceFilter,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}
