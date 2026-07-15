import { useState } from "react";
import { Layout, Select } from "antd";
import Sidebar from "./_ui/Sidebar";
import ChatPanel from "./chat/_ui/ChatPanel";
import HintsPanel from "./hints/_ui/HintsPanel";
import SolutionPanel from "./solution/_ui/SolutionPanel";
import { useChatThreads } from "./chat/_logic/useChatThreads";
import {
  GRADE_OPTIONS,
  SCHOOL_LEVEL_OPTIONS,
  useTutorPreferences,
} from "./_logic/useTutorPreferences";

export default function TutorPage() {
  const [collapsed, setCollapsed] = useState(false);
  const [activeTab, setActiveTab] = useState("chat");
  const chatThreads = useChatThreads();
  const preferences = useTutorPreferences();

  function handleSelectTab(key: string) {
    setActiveTab(key);
  }

  function handleNewChat() {
    setActiveTab("chat");
    chatThreads.startNewChat();
  }

  function handleLoadThread(id: string) {
    setActiveTab("chat");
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
          activeTab={activeTab}
          onSelectTab={handleSelectTab}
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
        <div className="app-topbar">
          <Select
            allowClear
            placeholder="School"
            value={preferences.school ?? undefined}
            onChange={(value) => preferences.setSchool(value ?? null)}
            options={SCHOOL_LEVEL_OPTIONS}
            className="app-topbar-select"
            popupMatchSelectWidth={false}
            aria-label="Select school"
          />
          <Select
            allowClear
            placeholder="Grade"
            value={preferences.grade ?? undefined}
            onChange={(value) => preferences.setGrade(value ?? null)}
            options={GRADE_OPTIONS}
            className="app-topbar-select"
            popupMatchSelectWidth={false}
            aria-label="Select grade"
          />
        </div>
        <Layout.Content className="app-content">
          {activeTab === "chat" && (
            <ChatPanel
              chatThreads={chatThreads}
              grade={preferences.grade}
              school={preferences.school}
            />
          )}
          {activeTab === "hints" && (
            <HintsPanel grade={preferences.grade} school={preferences.school} />
          )}
          {activeTab === "solution" && (
            <SolutionPanel grade={preferences.grade} school={preferences.school} />
          )}
        </Layout.Content>
      </Layout>
    </Layout>
  );
}
