import { useState, type Dispatch, type SetStateAction } from "react";
import { streamChat } from "../../../lib/api";
import type { ChatMessage } from "../../../lib/types";

interface StatusEvent {
  status: string;
}

// Maps the backend's `status` event kind (src/status.py's StatusStage) to
// the live status line shown above the input while a reply is in flight.
function statusText({ status }: StatusEvent): string | null {
  switch (status) {
    case "routing":
      return "Routing…";
    case "summarizing":
      return "Summarizing conversation…";
    case "selecting_tools":
      return "Choosing tools…";
    case "calling_tool":
      return "Searching…";
    case "answering":
      return "Answering…";
    default:
      return null;
  }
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
  const [status, setStatus] = useState<string | null>(null);

  async function send(text: string, imagePath: string | null) {
    if (!text || sending) return;
    setSending(true);
    setStatus(statusText({ status: "routing" }));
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
            setStatus(statusText(JSON.parse(data)));
          } else if (event === "token") {
            setStatus(null);
            replyText += data;
            const snapshot = replyText;
            setMessages((prev) => {
              const next = [...prev];
              next[assistantIndex] = { role: "assistant", content: snapshot };
              return next;
            });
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
      setStatus(null);
      onSent?.();
    }
  }

  return { send, sending, status };
}
