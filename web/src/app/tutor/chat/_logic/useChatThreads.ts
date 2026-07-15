import { useEffect, useState } from "react";
import { ApiError, getJSON, patchNoContent, sendNoContent } from "../../../../lib/api";
import type {
  ChatMessage,
  ChatThreadDetail,
  ChatThreadPage,
  ChatThreadSummary,
} from "../../../../lib/types";

const THREAD_STORAGE_KEY = "chatThreadId";
const THREAD_LIST_PAGE_SIZE = 20;
const MESSAGE_PAGE_SIZE = 30;

export function useChatThreads() {
  const [threads, setThreads] = useState<ChatThreadSummary[]>([]);
  const [threadsHasMore, setThreadsHasMore] = useState(false);
  const [loadingMoreThreads, setLoadingMoreThreads] = useState(false);
  const [threadId, setThreadId] = useState<string | null>(() =>
    sessionStorage.getItem(THREAD_STORAGE_KEY)
  );
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [hasMoreMessages, setHasMoreMessages] = useState(false);
  const [nextBefore, setNextBefore] = useState<number | null>(null);
  const [loadingMoreMessages, setLoadingMoreMessages] = useState(false);

  // Re-fetches from the top, but at least as many threads as are already
  // showing — otherwise a resync after sending a message (see `onSent` in
  // ChatPanel) would silently drop threads the user had already scrolled
  // past the first page to load.
  const refreshThreads = async () => {
    try {
      const limit = Math.max(threads.length, THREAD_LIST_PAGE_SIZE);
      const page = await getJSON<ChatThreadPage>(
        `/tutor/chat/threads?limit=${limit}&offset=0`
      );
      setThreads(page.threads);
      setThreadsHasMore(page.has_more);
    } catch {
      // backend unreachable; leave the existing list as-is
    }
  };

  async function loadMoreThreads() {
    if (!threadsHasMore || loadingMoreThreads) return;
    setLoadingMoreThreads(true);
    try {
      const page = await getJSON<ChatThreadPage>(
        `/tutor/chat/threads?limit=${THREAD_LIST_PAGE_SIZE}&offset=${threads.length}`
      );
      setThreads((prev) => [...prev, ...page.threads]);
      setThreadsHasMore(page.has_more);
    } catch {
      // leave the list as-is; scrolling again retries
    } finally {
      setLoadingMoreThreads(false);
    }
  }

  async function loadThread(id: string) {
    try {
      const detail = await getJSON<ChatThreadDetail>(
        `/tutor/chat/threads/${encodeURIComponent(id)}?limit=${MESSAGE_PAGE_SIZE}`
      );
      setThreadId(id);
      sessionStorage.setItem(THREAD_STORAGE_KEY, id);
      setMessages(detail.messages);
      setHasMoreMessages(detail.has_more);
      setNextBefore(detail.next_before);
    } catch (err) {
      // A stored thread that's gone server-side (deleted, or the DB was
      // reseeded) 404s on auto-load — that's a stale pointer, not an error
      // worth showing. Clear it and fall back to a fresh chat.
      if (err instanceof ApiError && err.status === 404) {
        startNewChat();
        return;
      }
      setMessages((prev) => [
        ...prev,
        { role: "error", content: `Couldn't load conversation: ${err}`, need_verified: false },
      ]);
    }
  }

  async function loadOlderMessages() {
    if (!threadId || !hasMoreMessages || nextBefore === null || loadingMoreMessages) return;
    setLoadingMoreMessages(true);
    try {
      const detail = await getJSON<ChatThreadDetail>(
        `/tutor/chat/threads/${encodeURIComponent(threadId)}?limit=${MESSAGE_PAGE_SIZE}&before=${nextBefore}`
      );
      setMessages((prev) => [...detail.messages, ...prev]);
      setHasMoreMessages(detail.has_more);
      setNextBefore(detail.next_before);
    } catch {
      // leave history as-is; scrolling again retries
    } finally {
      setLoadingMoreMessages(false);
    }
  }

  // Optimistically flips the flag (and floats pinned threads to the top,
  // roughly matching the backend's `ORDER BY pinned_at DESC NULLS LAST,
  // created_at DESC`) so the sidebar reacts immediately; `refreshThreads`
  // reconciles with the server's actual ordering right after.
  async function togglePinned(id: string, pinned: boolean) {
    setThreads((prev) => {
      const next = prev.map((t) => (t.thread_id === id ? { ...t, pinned } : t));
      return [...next.filter((t) => t.pinned), ...next.filter((t) => !t.pinned)];
    });
    try {
      await sendNoContent(
        `/tutor/chat/threads/${encodeURIComponent(id)}/pin`,
        pinned ? "POST" : "DELETE"
      );
    } finally {
      refreshThreads();
    }
  }

  async function renameThread(id: string, title: string) {
    setThreads((prev) => prev.map((t) => (t.thread_id === id ? { ...t, title } : t)));
    try {
      await patchNoContent(`/tutor/chat/threads/${encodeURIComponent(id)}`, { title });
    } finally {
      refreshThreads();
    }
  }

  async function deleteThread(id: string) {
    setThreads((prev) => prev.filter((t) => t.thread_id !== id));
    if (threadId === id) startNewChat();
    try {
      await sendNoContent(`/tutor/chat/threads/${encodeURIComponent(id)}`, "DELETE");
    } finally {
      refreshThreads();
    }
  }

  function startNewChat() {
    setThreadId(null);
    sessionStorage.removeItem(THREAD_STORAGE_KEY);
    setMessages([]);
    setHasMoreMessages(false);
    setNextBefore(null);
  }

  function setActiveThreadId(id: string) {
    setThreadId(id);
    sessionStorage.setItem(THREAD_STORAGE_KEY, id);
  }

  useEffect(() => {
    refreshThreads();
    if (threadId) loadThread(threadId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    threads,
    threadsHasMore,
    loadingMoreThreads,
    loadMoreThreads,
    togglePinned,
    renameThread,
    deleteThread,
    threadId,
    messages,
    setMessages,
    hasMoreMessages,
    loadingMoreMessages,
    loadOlderMessages,
    loadThread,
    startNewChat,
    setActiveThreadId,
    refreshThreads,
  };
}
