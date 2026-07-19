import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { streamChat } from "../../../lib/api";
import type { ChatMessage } from "../../../lib/types";

interface StatusEvent {
  status: string;
}

export interface ContextUsage {
  used: number;
  total: number;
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

  async function send(text: string, imagePath: string | null) {
    if (!text || sending) return;
    setSending(true);
    setCurrentStatus(null);
    pushStatus(statusLabel({ status: "routing" }));
    const assistantIndex = messages.length + 1;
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
    try {
      await streamChat(
        {
          message: text,
          thread_id: threadId,
          image_path: imagePath || null,
        },
        (event, data) => {
          if (event === "thread") {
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
          } else if (event === "error") {
            setMessages((prev) => [...prev, { role: "error", content: data }]);
          }
        }
      );
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", content: String(err) }]);
    } finally {
      setMessages((prev) =>
        prev[assistantIndex] && !prev[assistantIndex].content
          ? prev.filter((_, i) => i !== assistantIndex)
          : prev
      );
      setSending(false);
      setCurrentStatus(null);
      onSent?.();
    }
  }

  const status = renderStatusLine(currentStatus, Date.now());

  return { send, sending, status, contextUsage };
}
