import { useEffect, useRef, useState, type ClipboardEvent } from "react";
import { Button, Flex, message as messageApi, Progress, Select, Tooltip, Typography } from "antd";
import { ArrowUpOutlined, CopyOutlined, LikeOutlined, PaperClipOutlined } from "@ant-design/icons";
import Markdown from "../../../components/common/Markdown";
import { useChatThreads } from "../_logic/useChatThreads";
import { useChatStream } from "../_logic/useChatStream";
import { useDocumentFilter } from "../_logic/useDocumentFilter";
import { useImageAttachment } from "../../../hooks/useImageAttachment";
import { useImageDropZone } from "../../../hooks/useImageDropZone";

// A document with no retrievable chunks yet — excluded from the dropdown's
// selectable options (still shown, disabled, so a pending upload doesn't
// just vanish from the list).
const SEARCHABLE_DOCUMENT_STATUS = "READY";

// Scrolling within this many px of the top triggers loading the next page of
// older messages — close enough to feel instant, far enough to start the
// fetch before the user actually hits the edge.
const SCROLL_LOAD_THRESHOLD_PX = 80;

// Mirrors ChatRequest.message's Field(max_length=...) in src/api/schemas.py —
// keep in sync; the backend limit is what actually enforces this.
const MAX_MESSAGE_LENGTH = 8000;

interface ChatPanelProps {
  chatThreads: ReturnType<typeof useChatThreads>;
}

export default function ChatPanel({ chatThreads }: ChatPanelProps) {
  const [input, setInput] = useState("");
  const logRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const prevLogScrollHeightRef = useRef<number | null>(null);
  const {
    threadId,
    messages,
    setMessages,
    hasMoreMessages,
    loadingMoreMessages,
    loadOlderMessages,
    setActiveThreadId,
    refreshThreads,
    startNewChat,
  } = chatThreads;
  const { send, sending, status, contextUsage, threadFull } = useChatStream({
    threadId,
    setActiveThreadId,
    messages,
    setMessages,
    onSent: refreshThreads,
  });
  const { documents, selectedDocumentIds, setSelectedDocumentIds } = useDocumentFilter(threadId);
  const contextPercent = contextUsage
    ? Math.min(100, Math.round((contextUsage.used / contextUsage.total) * 100))
    : 0;
  const image = useImageAttachment();
  const { isDragging, dropHandlers } = useImageDropZone(image);

  useEffect(() => {
    const el = logRef.current;
    if (!el) return;
    if (prevLogScrollHeightRef.current !== null) {
      // Older messages were just prepended — keep whatever the user was
      // looking at in view instead of yanking the scroll back to the top.
      el.scrollTop += el.scrollHeight - prevLogScrollHeightRef.current;
      prevLogScrollHeightRef.current = null;
    } else {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  function handleLogScroll() {
    const el = logRef.current;
    if (!el || loadingMoreMessages || !hasMoreMessages) return;
    if (el.scrollTop < SCROLL_LOAD_THRESHOLD_PX) {
      prevLogScrollHeightRef.current = el.scrollHeight;
      loadOlderMessages();
    }
  }

  function handleSend() {
    const text = input.trim();
    if (!text) return;
    setInput("");
    send(text, image.path, selectedDocumentIds.length ? selectedDocumentIds : null);
    image.clear();
    const el = textareaRef.current;
    if (el) el.style.height = "auto";
  }

  function handleInputChange(value: string) {
    setInput(value.slice(0, MAX_MESSAGE_LENGTH));
    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight}px`;
    }
  }

  // A full thread is closed for new turns — start a fresh one and restore the
  // message the user just tried to send so they can resend it there. Clearing
  // threadId also dismisses the banner (see useChatStream's threadId effect).
  function handleStartNewChat() {
    const restore = threadFull?.attemptedText ?? "";
    startNewChat();
    setInput(restore);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight}px`;
      el.focus();
    });
  }

  function handlePaste(e: ClipboardEvent<HTMLTextAreaElement>) {
    const file = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (file) image.attach(file);
  }

  async function handleCopy(content: string) {
    try {
      await navigator.clipboard.writeText(content);
      messageApi.success("Copied to clipboard");
    } catch {
      messageApi.error("Couldn't copy — your browser blocked clipboard access");
    }
  }

  return (
    <Flex
      vertical
      flex={1}
      className={`chat-main${isDragging ? " drag-active" : ""}`}
      {...dropHandlers}
    >
      <div className="chat-header">
        <Select
          mode="multiple"
          allowClear
          className="chat-document-select"
          placeholder="All documents"
          maxTagCount={2}
          value={selectedDocumentIds}
          onChange={setSelectedDocumentIds}
          options={documents.map((doc) => ({
            value: doc.id,
            label: doc.title || doc.source_uri || doc.id,
            disabled: doc.status !== SEARCHABLE_DOCUMENT_STATUS,
          }))}
        />
      </div>
      <div className="chat-log" ref={logRef} onScroll={handleLogScroll}>
        {loadingMoreMessages && (
          <Typography.Text type="secondary" className="chat-log-status">
            Loading earlier messages…
          </Typography.Text>
        )}
        {messages.map((msg, i) => (
          <div key={i} className={`msg ${msg.role}`}>
            {msg.role === "error" ? msg.content : <Markdown text={msg.content} />}
            {msg.role === "assistant" && msg.content && (
              <div className="msg-actions">
                <Tooltip title="Copy">
                  <CopyOutlined className="msg-action-icon" onClick={() => handleCopy(msg.content)} />
                </Tooltip>
                <Tooltip title="Feedback">
                  <LikeOutlined className="msg-action-icon" />
                </Tooltip>
              </div>
            )}
          </div>
        ))}
        {isDragging && <div className="drop-overlay">Drop image to attach</div>}
      </div>

      <div className="chat-composer">
        {threadFull && (
          <div className="chat-thread-full">
            <Typography.Text strong>{threadFull.message}</Typography.Text>
            {threadFull.summary && (
              <details className="chat-thread-full-summary">
                <summary>Conversation summary</summary>
                <Markdown text={threadFull.summary} />
              </details>
            )}
            <Button type="primary" size="small" onClick={handleStartNewChat}>
              Start new chat
            </Button>
          </div>
        )}
        {status && (
          <Typography.Text type="secondary" className="chat-status-line">
            {status}
          </Typography.Text>
        )}
        {image.previewUrl && (
          <div className="chat-image-preview">
            <img src={image.previewUrl} alt="attached" />
            <Button size="small" onClick={image.clear}>
              Remove
            </Button>
            {image.uploading && <Typography.Text type="secondary">Uploading…</Typography.Text>}
          </div>
        )}
        {image.error && (
          <Typography.Text type="danger" className="chat-status-line">
            {image.error}
          </Typography.Text>
        )}
        <div className="chat-input-row">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) image.attach(file);
              e.target.value = "";
            }}
          />
          <Button
            type="text"
            shape="circle"
            className="chat-attach-btn"
            aria-label="Attach image"
            icon={<PaperClipOutlined />}
            onClick={() => fileInputRef.current?.click()}
          />
          <textarea
            ref={textareaRef}
            className="chat-input-textarea"
            rows={1}
            placeholder="Ask about your documents…"
            value={input}
            maxLength={MAX_MESSAGE_LENGTH}
            disabled={!!threadFull}
            onChange={(e) => handleInputChange(e.target.value)}
            onPaste={handlePaste}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
          />
          <Tooltip
            title={
              contextUsage
                ? `Thread usage: ${contextUsage.used.toLocaleString()} / ${contextUsage.total.toLocaleString()} tokens (${contextPercent}%)`
                : "Thread usage: no messages yet"
            }
            trigger={["hover", "click"]}
          >
            <span className="chat-send-wrap">
              <Progress
                type="circle"
                percent={contextPercent}
                size={40}
                showInfo={false}
                strokeWidth={6}
                className="chat-send-ring"
              />
              <Button
                type="primary"
                shape="circle"
                className="chat-send-btn"
                aria-label="Send"
                icon={<ArrowUpOutlined />}
                onClick={handleSend}
                loading={sending || image.uploading}
                disabled={!input.trim() || !!threadFull}
              />
            </span>
          </Tooltip>
        </div>
      </div>
    </Flex>
  );
}
