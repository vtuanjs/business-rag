import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { ToolDetail, ToolPage, ToolSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

interface Filters {
  domainId: string | null;
  search: string | null;
}

// Loads a page of the synced tool catalog (`just sync-tools`) for the Tools
// tab, re-fetching whenever the domain/search filters or the page offset
// change. Mirrors the backend's limit/offset + has_more contract
// (api.admin.list_tools), same shape as the other admin list hooks. Read-only:
// tools.TOOL_REGISTRY stays the runtime source of truth.
export function useTools() {
  const [items, setItems] = useState<ToolSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [filters, setFilters] = useState<Filters>({ domainId: null, search: null });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (filters.domainId) params.set("domain_id", filters.domainId);
    if (filters.search) params.set("search", filters.search);
    try {
      const page = await getJSON<ToolPage>(`/admin/tools?${params.toString()}`);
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

  function setDomainFilter(domainId: string | null) {
    setOffset(0);
    setFilters((f) => ({ ...f, domainId }));
  }

  function setSearchFilter(search: string | null) {
    setOffset(0);
    setFilters((f) => ({ ...f, search }));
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
    setDomainFilter,
    setSearchFilter,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}

export function useToolDetail(name: string | null) {
  const [detail, setDetail] = useState<ToolDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (name === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<ToolDetail>(`/admin/tools/${name}`)
      .then((result) => {
        if (!cancelled) setDetail(result);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [name]);

  return { detail, loading, error };
}
