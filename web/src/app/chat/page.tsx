import { useState } from "react";
import { Layout } from "antd";
import Sidebar from "./_ui/Sidebar";
import ChatPanel from "./_ui/ChatPanel";
import { useChatThreads } from "./_logic/useChatThreads";

export default function ChatPage() {
  const [collapsed, setCollapsed] = useState(false);
  const chatThreads = useChatThreads();

  function handleNewChat() {
    chatThreads.startNewChat();
  }

  function handleLoadThread(id: string) {
    chatThreads.loadThread(id);
  }

  return (
    <Layout className="app-shell">
      <Layout.Sider
        className="app-sidebar-wrap"
        width={260}
        collapsedWidth={64}
        collapsed={collapsed}
        trigger={null}
        theme="dark"
      >
        <Sidebar
          collapsed={collapsed}
          onToggleCollapsed={() => setCollapsed((c) => !c)}
          threads={chatThreads.threads}
          activeThreadId={chatThreads.threadId}
          threadsHasMore={chatThreads.threadsHasMore}
          loadingMoreThreads={chatThreads.loadingMoreThreads}
          onLoadMoreThreads={chatThreads.loadMoreThreads}
          onLoadThread={handleLoadThread}
          onTogglePinned={chatThreads.togglePinned}
          onRenameThread={chatThreads.renameThread}
          onDeleteThread={chatThreads.deleteThread}
          onNewChat={handleNewChat}
        />
      </Layout.Sider>
      <Layout>
        <Layout.Content className="app-content">
          <ChatPanel chatThreads={chatThreads} />
        </Layout.Content>
      </Layout>
    </Layout>
  );
}
