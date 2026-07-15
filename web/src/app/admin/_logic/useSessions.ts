import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SessionPage, SessionSummary, TraceSessionKind } from "../../../lib/types";

const PAGE_SIZE = 20;

interface Filters {
  kind: TraceSessionKind | null;
}

// Loads a page of sessions for the /admin Sessions tab, re-fetching whenever
// the kind filter or the page offset changes. Mirrors the backend's
// limit/offset + has_more contract (ai_tutor.api.admin.list_sessions).
export function useSessions() {
  const [items, setItems] = useState<SessionSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [filters, setFilters] = useState<Filters>({ kind: null });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (filters.kind) params.set("kind", filters.kind);
    try {
      const page = await getJSON<SessionPage>(`/admin/sessions?${params.toString()}`);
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

  function setKindFilter(kind: TraceSessionKind | null) {
    setOffset(0);
    setFilters({ kind });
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
    setKindFilter,
    nextPage: () => setOffset((o) => o + PAGE_SIZE),
    prevPage: () => setOffset((o) => Math.max(0, o - PAGE_SIZE)),
    reload: load,
  };
}
