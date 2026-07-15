import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SpanPage, SpanSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

export type SpanKindFilter =
  | "FLOW_METHOD"
  | "TOOL"
  | "TOOL_DOMAIN"
  | "MODEL_ATTEMPT"
  | "GATEWAY_CALL"
  | "KV_CACHE_HIT"
  | "SEMANTIC_CACHE_HIT"
  | "AI_TOOL_DOMAIN_EXEMPLARS"
  | "AI_TOOL_EXEMPLARS"
  | "FEW_SHOT_EXEMPLARS";

interface Filters {
  kind: SpanKindFilter | null;
}

// Loads a page of the flat, cross-session span list for the /admin Spans
// tab — Langfuse's "Tracing" table is an observation list, not a trace list,
// so this hits GET /admin/spans rather than /admin/sessions.
export function useSpans() {
  const [items, setItems] = useState<SpanSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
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
      const page = await getJSON<SpanPage>(`/admin/spans?${params.toString()}`);
      setItems(page.items);
      setHasMore(page.has_more);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [offset, filters]);

  useEffect(() => {
    load();
  }, [load]);

  function setKindFilter(kind: SpanKindFilter | null) {
    setOffset(0);
    setFilters({ kind });
  }

  return {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    filters,
    setKindFilter,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}
