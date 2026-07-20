import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { getJSON, streamChat } from "../../../lib/api";
import type { ChatMessage } from "../../../lib/types";

interface StatusEvent {
  status: string;
}

export interface ContextUsage {
  used: number;
  total: number;
}

// A thread that hit its hard length cap (backend `thread_full` SSE event,
// Settings.max_thread_tokens): the turn was refused, not answered. `summary`
// is a carry-over summary of the whole conversation; `attemptedText` is the
// message the user just tried to send, so "Start new chat" can restore it.
export interface ThreadFull {
  message: string;
  summary: string | null;
  attemptedText: string;
}

interface StatusEntry {
  label: string;
  startedAt: number;
}

// Maps the backend's `status` event kind (src/status.py's StatusStage) to the
// short label shown for the current stage — elapsed time is appended
// separately (see `renderStatusLine`), so these deliberately carry no
// trailing "…"/punctuation.
function statusLabel({ status }: StatusEvent): string | null {
  switch (status) {
    case "routing":
      return "Routing";
    case "summarizing":
      return "Summarizing conversation";
    case "selecting_tools":
      return "Choosing tools";
    case "calling_tool":
      return "Searching";
    case "answering":
      return "Answering";
    default:
      return null;
  }
}

function elapsedSeconds(entry: StatusEntry, now: number): number {
  return Math.max(0, Math.round((now - entry.startedAt) / 1000));
}

// "Searching (3s)…" — only the current stage, tagged with how long it's
// been running; a new stage replaces the previous one entirely rather than
// accumulating alongside it.
function renderStatusLine(entry: StatusEntry | null, now: number): string | null {
  if (!entry) return null;
  return `${entry.label} (${elapsedSeconds(entry, now)}s)…`;
}

interface UseChatStreamArgs {
  threadId: string | null;
  setActiveThreadId: (id: string) => void;
  messages: ChatMessage[];
  setMessages: Dispatch<SetStateAction<ChatMessage[]>>;
  onSent?: () => void;
}

export function useChatStream({
  threadId,
  setActiveThreadId,
  messages,
  setMessages,
  onSent,
}: UseChatStreamArgs) {
  const [sending, setSending] = useState(false);
  const [currentStatus, setCurrentStatus] = useState<StatusEntry | null>(null);
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(null);
  const [threadFull, setThreadFull] = useState<ThreadFull | null>(null);
  // The thread a live banner belongs to. A refused turn assigns threadId (via
  // the `thread` event) in the *same* turn it raises the banner, so clearing
  // on any threadId change would wipe the banner instantly — clear only when
  // the user navigates to a *different* thread than the one it was raised for.
  const bannerThreadRef = useRef<string | null>(null);

  useEffect(() => {
    if (threadFull && bannerThreadRef.current !== threadId) {
      setThreadFull(null);
    }
  }, [threadId, threadFull]);

  // Clear the ring on a new chat / thread switch — it's about to be refetched
  // (or stays empty for a fresh thread). Doesn't run on a same-thread
  // follow-up (threadId unchanged), where the `done` event keeps it current.
  useEffect(() => {
    setContextUsage(null);
  }, [threadId]);

  // Populate the ring on page load / thread switch from the checkpointer, so
  // it survives a refresh. Skipped mid-turn (`sending`) — the `done` event is
  // authoritative then, and fetching could clobber it with a pre-checkpoint
  // read.
  useEffect(() => {
    if (sending || !threadId) return;
    let cancelled = false;
    getJSON<{ context_usage: ContextUsage | null }>(
      `/chat/threads/${encodeURIComponent(threadId)}/context`
    )
      .then((res) => {
        if (!cancelled) setContextUsage(res.context_usage);
      })
      .catch(() => {
        // A failed/absent fetch leaves the ring empty rather than erroring.
      });
    return () => {
      cancelled = true;
    };
  }, [threadId, sending]);
  // Forces a re-render every second while a turn is in flight so the
  // in-progress status entry's elapsed time keeps ticking up.
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!sending) return;
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [sending]);

  function pushStatus(label: string | null) {
    if (!label) return;
    setCurrentStatus((prev) => (prev && prev.label === label ? prev : { label, startedAt: Date.now() }));
  }

  async function send(text: string, imagePath: string | null, documentIds: string[] | null = null) {
    if (!text || sending) return;
    setSending(true);
    setCurrentStatus(null);
    setThreadFull(null);
    pushStatus(statusLabel({ status: "routing" }));
    const userIndex = messages.length;
    const assistantIndex = messages.length + 1;
    // Set when the backend refuses the turn (thread full): the message was
    // never processed or persisted, so both optimistic bubbles are dropped.
    let refused = false;
    // Mirror what the server persists (message text + a markdown image
    // link) in the locally-appended bubble too, so an attached image
    // renders inline immediately instead of only after a thread reload.
    const displayText = imagePath ? `${text}\n\n![attached image](${imagePath})` : text;
    setMessages((prev) => [
      ...prev,
      { role: "user", content: displayText },
      { role: "assistant", content: "" },
    ]);

    let replyText = "";
    // The thread this turn runs on — threadId for a follow-up, or the id the
    // `thread` event assigns for a brand-new thread; stamped onto the banner
    // so navigating away (but not this turn's own assignment) dismisses it.
    let turnThreadId = threadId;
    try {
      await streamChat(
        {
          message: text,
          thread_id: threadId,
          image_path: imagePath || null,
          document_ids: documentIds && documentIds.length ? documentIds : null,
        },
        (event, data) => {
          if (event === "thread") {
            turnThreadId = data;
            setActiveThreadId(data);
          } else if (event === "status") {
            pushStatus(statusLabel(JSON.parse(data)));
          } else if (event === "token") {
            setCurrentStatus(null);
            replyText += data;
            const snapshot = replyText;
            setMessages((prev) => {
              const next = [...prev];
              next[assistantIndex] = { role: "assistant", content: snapshot };
              return next;
            });
          } else if (event === "done") {
            const payload = data ? JSON.parse(data) : {};
            if (payload.context_usage) {
              setContextUsage(payload.context_usage);
            }
          } else if (event === "thread_full") {
            // Terminal: the thread hit its length cap and the turn was
            // refused. Show the banner + carry-over summary; the optimistic
            // bubbles are removed in `finally` since nothing was answered.
            refused = true;
            setCurrentStatus(null);
            bannerThreadRef.current = turnThreadId;
            const payload = JSON.parse(data);
            setThreadFull({
              message: payload.message,
              summary: payload.summary ?? null,
              attemptedText: text,
            });
          } else if (event === "error") {
            setMessages((prev) => [...prev, { role: "error", content: data }]);
          }
        }
      );
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", content: String(err) }]);
    } finally {
      setMessages((prev) => {
        // A refused turn was never sent — drop both optimistic bubbles.
        if (refused) {
          return prev.filter((_, i) => i !== assistantIndex && i !== userIndex);
        }
        return prev[assistantIndex] && !prev[assistantIndex].content
          ? prev.filter((_, i) => i !== assistantIndex)
          : prev;
      });
      setSending(false);
      setCurrentStatus(null);
      // A refused turn didn't change the thread, so don't refresh the sidebar.
      if (!refused) onSent?.();
    }
  }

  const status = renderStatusLine(currentStatus, Date.now());

  return { send, sending, status, contextUsage, threadFull };
}
