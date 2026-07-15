import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type {
  FewShotExampleDetail,
  FewShotExamplePage,
  FewShotExampleSummary,
} from "../../../lib/types";

const PAGE_SIZE = 20;

// "all" leaves the field unfiltered; "yes"/"no" map to the backend's
// has_hint/has_solution boolean query params.
export type CoverageFilter = "all" | "yes" | "no";

interface Filters {
  hasHint: CoverageFilter;
  hasSolution: CoverageFilter;
  search: string | null;
}

// Loads a page of the synced few-shot example bank (`just sync-examples`)
// for the Few-shot examples tab, re-fetching whenever the coverage/search
// filters or the page offset change. Mirrors the backend's limit/offset +
// has_more contract (api.admin.list_examples), same shape as
// useEscalations/useTools. Read-only: data/few_shot_examples/*/*.yaml stays
// the runtime source of truth.
export function useFewShotExamples() {
  const [items, setItems] = useState<FewShotExampleSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [filters, setFilters] = useState<Filters>({
    hasHint: "all",
    hasSolution: "all",
    search: null,
  });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (filters.hasHint !== "all") params.set("has_hint", String(filters.hasHint === "yes"));
    if (filters.hasSolution !== "all") {
      params.set("has_solution", String(filters.hasSolution === "yes"));
    }
    if (filters.search) params.set("search", filters.search);
    try {
      const page = await getJSON<FewShotExamplePage>(`/admin/examples?${params.toString()}`);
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

  function setHasHintFilter(hasHint: CoverageFilter) {
    setOffset(0);
    setFilters((f) => ({ ...f, hasHint }));
  }

  function setHasSolutionFilter(hasSolution: CoverageFilter) {
    setOffset(0);
    setFilters((f) => ({ ...f, hasSolution }));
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
    setHasHintFilter,
    setHasSolutionFilter,
    setSearchFilter,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}

export function useFewShotExampleDetail(key: string | null) {
  const [detail, setDetail] = useState<FewShotExampleDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (key === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<FewShotExampleDetail>(`/admin/examples/${key}`)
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
  }, [key]);

  return { detail, loading, error };
}
