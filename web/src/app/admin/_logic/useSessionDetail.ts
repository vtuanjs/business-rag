import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { ScoreSummary, SessionDetail, SpanSummary } from "../../../lib/types";

// Preserves object identity for spans/scores that haven't changed since the
// last fetch (compared by value, not just id) so a background refresh only
// produces new array entries for rows that actually changed or were newly
// added — a reload while auto-refresh is on then reads as new rows quietly
// appearing rather than the whole table flashing and rebuilding.
function mergeById<T extends { id: string }>(prev: T[], next: T[]): T[] {
  const prevById = new Map(prev.map((item) => [item.id, item]));
  return next.map((item) => {
    const prior = prevById.get(item.id);
    return prior && JSON.stringify(prior) === JSON.stringify(item) ? prior : item;
  });
}

function mergeSessionDetail(prev: SessionDetail | null, next: SessionDetail): SessionDetail {
  if (!prev || prev.id !== next.id) return next;
  return {
    ...next,
    spans: mergeById<SpanSummary>(prev.spans, next.spans),
    scores: mergeById<ScoreSummary>(prev.scores, next.scores),
  };
}

// Loads one session's waterfall (spans + scores) for the session detail
// page/drawer. `sessionId` is nullable so a caller (e.g. SessionDrawer, closed
// most of the time) can call this unconditionally without fetching until a
// session is actually selected. `active` gates the initial load — a caller
// passes `false` while its drawer isn't the one currently on top (e.g.
// SessionDrawer opened over EvalCaseDrawer), so a hidden drawer doesn't
// refetch in the background. `loading` only reflects the *first* fetch for a
// given session — once a session has data on screen, `reload` (manual button
// or an auto-refresh timer) fetches quietly in the background and merges the
// result via `mergeSessionDetail` instead of blanking the table.
export function useSessionDetail(sessionId: string | null, active = true) {
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const detailRef = useRef<SessionDetail | null>(null);

  const load = useCallback(async () => {
    if (!sessionId) {
      detailRef.current = null;
      setDetail(null);
      return;
    }
    const isInitialLoad = detailRef.current === null || detailRef.current.id !== sessionId;
    if (isInitialLoad) setLoading(true);
    setError(null);
    try {
      const next = await getJSON<SessionDetail>(`/admin/sessions/${sessionId}`);
      const merged = mergeSessionDetail(detailRef.current, next);
      detailRef.current = merged;
      setDetail(merged);
    } catch (err) {
      setError(String(err));
    } finally {
      if (isInitialLoad) setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
