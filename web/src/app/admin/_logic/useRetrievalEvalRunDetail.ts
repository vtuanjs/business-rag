import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON } from "../../../lib/api";
import type {
  RetrievalEvalCaseResultSummary,
  RetrievalEvalRunDetail,
} from "../../../lib/types";

// Preserves object identity for case results that haven't changed (same shape
// as useEvalRunDetail's mergeById) so a background refresh of a still-RUNNING
// run only produces new array entries for rows that actually changed.
function mergeById<T extends { id: string }>(prev: T[], next: T[]): T[] {
  const prevById = new Map(prev.map((item) => [item.id, item]));
  return next.map((item) => {
    const prior = prevById.get(item.id);
    return prior && JSON.stringify(prior) === JSON.stringify(item) ? prior : item;
  });
}

function mergeRunDetail(
  prev: RetrievalEvalRunDetail | null,
  next: RetrievalEvalRunDetail,
): RetrievalEvalRunDetail {
  if (!prev || prev.id !== next.id) return next;
  return {
    ...next,
    results: mergeById<RetrievalEvalCaseResultSummary>(prev.results, next.results),
  };
}

// Loads one retrieval eval run's full detail (per-case retrieved ids + metrics)
// for the Run drawer. Nullable `runId` so a caller can call this unconditionally
// before a row is selected. `loading` only reflects the first fetch for a given
// run — once results are on screen, `reload` fetches quietly and merges.
export function useRetrievalEvalRunDetail(runId: string | null, active = true) {
  const [detail, setDetail] = useState<RetrievalEvalRunDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const detailRef = useRef<RetrievalEvalRunDetail | null>(null);

  const load = useCallback(async () => {
    if (!runId) {
      detailRef.current = null;
      setDetail(null);
      return;
    }
    const isInitialLoad = detailRef.current === null || detailRef.current.id !== runId;
    if (isInitialLoad) setLoading(true);
    setError(null);
    try {
      const next = await getJSON<RetrievalEvalRunDetail>(`/admin/retrieval-evals/runs/${runId}`);
      const merged = mergeRunDetail(detailRef.current, next);
      detailRef.current = merged;
      setDetail(merged);
    } catch (err) {
      setError(String(err));
    } finally {
      if (isInitialLoad) setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
