import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SessionPage, SessionSummary } from "../../../lib/types";

// Backend has no thread-grouping endpoint — a `TraceSession` is one turn, not
// a conversation — so this groups the CHAT-kind page client-side by
// thread_id (the only kind that carries one). Good enough for the admin
// dashboard's conversation-level view (Langfuse's "Sessions"); a real
// aggregate query is future work if this ever needs to page past one fetch.
const FETCH_LIMIT = 100;

export interface ThreadGroup {
  threadId: string;
  turns: SessionSummary[];
  totalCostUsd: number | null;
  totalTokens: number | null;
  userId: number | null;
  lastActivity: string;
}

interface ThreadFilters {
  threadId: string;
  userId: string;
}

function groupByThread(items: SessionSummary[]): ThreadGroup[] {
  const byThread = new Map<string, SessionSummary[]>();
  for (const item of items) {
    if (!item.thread_id) continue;
    const bucket = byThread.get(item.thread_id) ?? [];
    bucket.push(item);
    byThread.set(item.thread_id, bucket);
  }

  const groups: ThreadGroup[] = [];
  for (const [threadId, turns] of byThread) {
    turns.sort((a, b) => new Date(a.started_at).getTime() - new Date(b.started_at).getTime());
    const costs = turns.map((t) => t.total_cost_usd).filter((v): v is number => v != null);
    const tokens = turns.map((t) => t.total_tokens).filter((v): v is number => v != null);
    groups.push({
      threadId,
      turns,
      totalCostUsd: costs.length ? costs.reduce((a, b) => a + b, 0) : null,
      totalTokens: tokens.length ? tokens.reduce((a, b) => a + b, 0) : null,
      userId: turns[0].user_id,
      lastActivity: turns[turns.length - 1].started_at,
    });
  }
  return groups.sort(
    (a, b) => new Date(b.lastActivity).getTime() - new Date(a.lastActivity).getTime()
  );
}

// Loads recent CHAT sessions and groups them into conversations for the
// /admin Sessions tab. `threadId`/`userId` are forwarded to the backend
// (`GET /admin/sessions?thread_id=&user_id=`) as plain column filters.
export function useThreadSessions() {
  const [groups, setGroups] = useState<ThreadGroup[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<ThreadFilters>({ threadId: "", userId: "" });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ kind: "CHAT", limit: String(FETCH_LIMIT) });
      if (filters.threadId) params.set("thread_id", filters.threadId);
      if (filters.userId) params.set("user_id", filters.userId);
      const page = await getJSON<SessionPage>(`/admin/sessions?${params.toString()}`);
      setGroups(groupByThread(page.items));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    load();
  }, [load]);

  return { groups, loading, error, filters, setFilters, reload: load };
}

// Same fetch-and-group as useThreadSessions, narrowed to one thread — backs
// the Sessions detail page (/admin/sessions/:threadId), which lists every
// trace (turn) in that conversation.
export function useThreadDetail(threadId: string) {
  const [group, setGroup] = useState<ThreadGroup | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        kind: "CHAT",
        thread_id: threadId,
        limit: String(FETCH_LIMIT),
      });
      const page = await getJSON<SessionPage>(`/admin/sessions?${params.toString()}`);
      const groups = groupByThread(page.items);
      setGroup(groups.find((g) => g.threadId === threadId) ?? null);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [threadId]);

  useEffect(() => {
    load();
  }, [load]);

  return { group, loading, error, reload: load };
}
