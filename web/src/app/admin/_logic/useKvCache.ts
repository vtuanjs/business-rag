import { useCallback, useEffect, useState } from "react";
import { ApiError, getJSON, sendNoContent } from "../../../lib/api";
import type { KVCacheEntrySummary, KVCachePage } from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads the Redis exact-match reply cache (`ChatCacheStore`) for the AI
// Gateway tab's KV Cache panel. Unlike every other admin list, this backend
// is a `SCAN` cursor, not offset/limit + has_more — so paging here is a
// simple "Next page" advance through `next_cursor` (0 = end), not
// BaseTable's `paging` prop. 404/503 (cache not configured) is a normal,
// user-visible state, not an error to alarm on.
export function useKvCache() {
  const [items, setItems] = useState<KVCacheEntrySummary[]>([]);
  const [cursor, setCursor] = useState(0);
  const [nextCursor, setNextCursor] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    setUnavailable(false);
    try {
      const page = await getJSON<KVCachePage>(
        `/admin/ai-gateway/kv-cache?cursor=${cursor}&count=${PAGE_SIZE}`
      );
      setItems(page.items);
      setNextCursor(page.next_cursor);
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        setUnavailable(true);
      } else {
        setError(String(err));
      }
    } finally {
      setLoading(false);
    }
  }, [cursor]);

  useEffect(() => {
    load();
  }, [load]);

  async function deleteEntry(key: string) {
    try {
      await sendNoContent(`/admin/ai-gateway/kv-cache/${encodeURIComponent(key)}`, "DELETE");
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

  async function clearAll() {
    try {
      await sendNoContent("/admin/ai-gateway/kv-cache/clear", "POST");
      setCursor(0);
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

  return {
    items,
    loading,
    error,
    unavailable,
    hasNextPage: nextCursor !== 0,
    hasPrevPage: cursor !== 0,
    goToNextPage: () => setCursor(nextCursor),
    goToFirstPage: () => setCursor(0),
    deleteEntry,
    clearAll,
    reload: load,
  };
}
