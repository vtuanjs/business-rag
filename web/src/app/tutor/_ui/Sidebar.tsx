import type { UIEvent } from "react";
import { useState } from "react";
import { Button, Flex, Input, List, Menu, Popconfirm, Typography } from "antd";
import {
  BulbOutlined,
  DeleteOutlined,
  EditOutlined,
  LogoutOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  MessageOutlined,
  PlusOutlined,
  PushpinFilled,
  PushpinOutlined,
  SafetyOutlined,
  SolutionOutlined,
} from "@ant-design/icons";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../../../hooks/useAuth";
import { logout } from "../../../lib/auth";
import type { ChatThreadSummary } from "../../../lib/types";

const NAV_ITEMS = [
  { key: "chat", icon: <MessageOutlined />, label: "Chat" },
  { key: "hints", icon: <BulbOutlined />, label: "Hints" },
  { key: "solution", icon: <SolutionOutlined />, label: "Solution" },
];

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  activeTab: string;
  onSelectTab: (key: string) => void;
  threads: ChatThreadSummary[];
  activeThreadId: string | null;
  threadsHasMore: boolean;
  loadingMoreThreads: boolean;
  onLoadMoreThreads: () => void;
  onLoadThread: (id: string) => void;
  onTogglePinned: (id: string, pinned: boolean) => void;
  onRenameThread: (id: string, title: string) => void;
  onDeleteThread: (id: string) => void;
  onNewChat: () => void;
}

export default function Sidebar({
  collapsed,
  onToggleCollapsed,
  activeTab,
  onSelectTab,
  threads,
  activeThreadId,
  threadsHasMore,
  loadingMoreThreads,
  onLoadMoreThreads,
  onLoadThread,
  onTogglePinned,
  onRenameThread,
  onDeleteThread,
  onNewChat,
}: SidebarProps) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingValue, setEditingValue] = useState("");

  function startEditing(id: string, currentTitle: string) {
    setEditingId(id);
    setEditingValue(currentTitle);
  }

  function commitRename(id: string) {
    setEditingId(null);
    const title = editingValue.trim();
    if (title) onRenameThread(id, title);
  }

  function handleSidebarScroll(e: UIEvent<HTMLDivElement>) {
    const el = e.currentTarget;
    if (loadingMoreThreads || !threadsHasMore) return;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 80) {
      onLoadMoreThreads();
    }
  }

  return (
    <Flex
      vertical
      className={`app-sidebar${collapsed ? " collapsed" : ""}`}
      justify="space-between"
    >
      <Flex vertical gap={12} className="app-sidebar-top">
        <Flex align="center" justify={collapsed ? "center" : "space-between"}>
          {!collapsed && (
            <Typography.Title level={5} style={{ margin: 0 }}>
              Study Buddy
            </Typography.Title>
          )}
          <Button
            type="text"
            size="small"
            icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
            onClick={onToggleCollapsed}
          />
        </Flex>

        <Menu
          mode="inline"
          selectedKeys={[activeTab]}
          items={NAV_ITEMS}
          onClick={({ key }) => onSelectTab(key)}
          inlineCollapsed={collapsed}
        />

        {activeTab === "chat" && (
          <>
            <Button
              block={!collapsed}
              icon={<PlusOutlined />}
              onClick={onNewChat}
              title="New chat"
            >
              {!collapsed && "New chat"}
            </Button>

            {!collapsed && (
              <div className="chat-thread-list" onScroll={handleSidebarScroll}>
                <List
                  size="small"
                  dataSource={threads}
                  locale={{ emptyText: "No conversations yet" }}
                  renderItem={(thread) => (
                    <List.Item
                      className={`chat-thread-item${
                        thread.thread_id === activeThreadId ? " active" : ""
                      }`}
                      onClick={() => onLoadThread(thread.thread_id)}
                    >
                      {editingId === thread.thread_id ? (
                        <Input
                          size="small"
                          autoFocus
                          className="chat-thread-title-input"
                          value={editingValue}
                          onChange={(e) => setEditingValue(e.target.value)}
                          onPressEnter={() => commitRename(thread.thread_id)}
                          onBlur={() => commitRename(thread.thread_id)}
                          onClick={(e) => e.stopPropagation()}
                        />
                      ) : (
                        <Typography.Text ellipsis className="chat-thread-title">
                          {thread.title || "(untitled)"}
                        </Typography.Text>
                      )}
                      <Button
                        type="text"
                        size="small"
                        className={`chat-thread-pin${thread.pinned ? " pinned" : ""}`}
                        aria-label={thread.pinned ? "Unpin conversation" : "Pin conversation"}
                        icon={thread.pinned ? <PushpinFilled /> : <PushpinOutlined />}
                        onClick={(e) => {
                          e.stopPropagation();
                          onTogglePinned(thread.thread_id, !thread.pinned);
                        }}
                      />
                      <Button
                        type="text"
                        size="small"
                        className="chat-thread-rename"
                        aria-label="Rename conversation"
                        icon={<EditOutlined />}
                        onClick={(e) => {
                          e.stopPropagation();
                          startEditing(thread.thread_id, thread.title);
                        }}
                      />
                      <Popconfirm
                        title="Delete this conversation?"
                        onConfirm={() => onDeleteThread(thread.thread_id)}
                      >
                        <Button
                          type="text"
                          size="small"
                          className="chat-thread-delete"
                          aria-label="Delete conversation"
                          icon={<DeleteOutlined />}
                          onClick={(e) => e.stopPropagation()}
                        />
                      </Popconfirm>
                    </List.Item>
                  )}
                />
                {loadingMoreThreads && (
                  <Typography.Text type="secondary" className="chat-thread-list-status">
                    Loading more…
                  </Typography.Text>
                )}
              </div>
            )}
          </>
        )}
      </Flex>

      <Flex vertical gap={8} className="app-sidebar-footer">
        {!collapsed && user && (
          <Typography.Text ellipsis className="muted">
            {user.email}
          </Typography.Text>
        )}
        {user?.type === "ADMIN" && (
          <Button
            size="small"
            icon={<SafetyOutlined />}
            onClick={() => navigate("/admin")}
            title="Admin"
            block={!collapsed}
          >
            {!collapsed && "Admin"}
          </Button>
        )}
        <Button
          size="small"
          icon={<LogoutOutlined />}
          onClick={logout}
          title="Sign out"
          block={!collapsed}
        >
          {!collapsed && "Sign out"}
        </Button>
      </Flex>
    </Flex>
  );
}
