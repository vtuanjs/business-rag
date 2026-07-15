import { useState, type Dispatch, type SetStateAction } from "react";
import { streamChat } from "../../../../lib/api";
import type { ChatMessage } from "../../../../lib/types";

interface StatusEvent {
  status: string;
  agent?: string;
  tool?: string;
}

// Maps the backend's `status` event kind (ai_tutor.status.emit_status) to
// the live status line shown above the input while a reply is in flight.
function statusText({ status, agent, tool }: StatusEvent): string | null {
  switch (status) {
    case "routing":
      return "Routing…";
    case "summarizing":
      return "Summarizing conversation…";
    case "selecting_tools":
      return "Choosing tools…";
    case "thinking":
      return "Thinking…";
    case "delegating":
      return `Delegating to ${agent}…`;
    case "calling_tool":
      return `Calling tool ${tool}…`;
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
  grade?: string | null;
  school?: string | null;
}

export function useChatStream({
  threadId,
  setActiveThreadId,
  messages,
  setMessages,
  onSent,
  grade,
  school,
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
      { role: "user", content: displayText, need_verified: false },
      { role: "assistant", content: "", need_verified: false },
    ]);

    let replyText = "";
    try {
      await streamChat(
        {
          message: text,
          thread_id: threadId,
          image_path: imagePath || null,
          grade: grade || null,
          school: school || null,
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
              next[assistantIndex] = { role: "assistant", content: snapshot, need_verified: false };
              return next;
            });
          } else if (event === "done") {
            const needVerified = data ? Boolean(JSON.parse(data).need_verified) : false;
            if (needVerified) {
              setMessages((prev) => {
                const next = [...prev];
                if (next[assistantIndex]) {
                  next[assistantIndex] = { ...next[assistantIndex], need_verified: true };
                }
                return next;
              });
            }
          } else if (event === "error") {
            setMessages((prev) => [...prev, { role: "error", content: data, need_verified: false }]);
          }
        }
      );
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "error", content: String(err), need_verified: false },
      ]);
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
