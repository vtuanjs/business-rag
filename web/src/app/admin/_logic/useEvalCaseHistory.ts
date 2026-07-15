import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalCaseHistoryEntry, EvalCaseHistoryResponse } from "../../../lib/types";

// Preserves object identity for entries that haven't changed (same shape as
// useSessionDetail's mergeById, keyed on run_id since entries have no `id`)
// so a background refresh only produces new array entries for runs that
// actually changed rather than rebuilding the whole history table.
function mergeEntries(
  prev: EvalCaseHistoryEntry[],
  next: EvalCaseHistoryEntry[]
): EvalCaseHistoryEntry[] {
  const prevByRunId = new Map(prev.map((entry) => [entry.run_id, entry]));
  return next.map((entry) => {
    const prior = prevByRunId.get(entry.run_id);
    return prior && JSON.stringify(prior) === JSON.stringify(entry) ? prior : entry;
  });
}

function mergeHistory(
  prev: EvalCaseHistoryResponse | null,
  next: EvalCaseHistoryResponse
): EvalCaseHistoryResponse {
  if (!prev || prev.case_id !== next.case_id) return next;
  return { ...next, entries: mergeEntries(prev.entries, next.entries) };
}

// Loads one test case's full run history within a suite, for the case
// detail drawer. Nullable params (mirrors useSessionDetail) so a caller can
// call this unconditionally before a case is selected. `loading` only
// reflects the first fetch for a given case — once history is on screen,
// `reload` (manual button or an auto-refresh timer) fetches quietly in the
// background and merges the result instead of blanking the table.
export function useEvalCaseHistory(
  suiteId: string | null,
  caseId: string | null,
  active = true
) {
  const [detail, setDetail] = useState<EvalCaseHistoryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const detailRef = useRef<EvalCaseHistoryResponse | null>(null);

  const load = useCallback(async () => {
    if (!suiteId || !caseId) {
      detailRef.current = null;
      setDetail(null);
      return;
    }
    const isInitialLoad = detailRef.current === null || detailRef.current.case_id !== caseId;
    if (isInitialLoad) setLoading(true);
    setError(null);
    try {
      const next = await getJSON<EvalCaseHistoryResponse>(
        `/admin/evals/suites/${suiteId}/cases/${caseId}/history`
      );
      const merged = mergeHistory(detailRef.current, next);
      detailRef.current = merged;
      setDetail(merged);
    } catch (err) {
      setError(String(err));
    } finally {
      if (isInitialLoad) setLoading(false);
    }
  }, [suiteId, caseId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
