import { Alert, Flex, Input, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate } from "react-router-dom";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import RefreshControl from "../../../components/common/RefreshControl";
import { type ThreadGroup, useThreadSessions } from "../_logic/useThreadSessions";

// Conversation-level rollup (Langfuse's "Sessions", grouping multiple sessions
// together) — each row is one chat thread. Clicking through navigates to a
// full page (/admin/thread/:threadId) listing every session in that thread;
// clicking a session there opens a Drawer (SessionDrawer), same as Langfuse.
export default function SessionsTab() {
  const navigate = useNavigate();
  const { groups, loading, error, filters, setFilters, reload } = useThreadSessions();

  const columns: ColumnsType<ThreadGroup> = [
    {
      title: "Thread",
      dataIndex: "threadId",
      width: 270,
      render: (value: string) => <IdCell value={value} />,
    },
    {
      title: "Sessions",
      key: "turns",
      width: 90,
      render: (_: unknown, group: ThreadGroup) => group.turns.length,
    },
    {
      title: "Cost",
      dataIndex: "totalCostUsd",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Tokens",
      dataIndex: "totalTokens",
      width: 100,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "User ID",
      dataIndex: "userId",
      width: 120,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "Last activity",
      dataIndex: "lastActivity",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <>
      <Flex align="center" justify="space-between" style={{ marginBottom: 16 }}>
        <Typography.Title level={3} style={{ margin: 0 }}>
          Thread
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>

      <Flex gap={12} style={{ marginBottom: 16 }}>
        <Input
          placeholder="Filter by thread ID"
          allowClear
          value={filters.threadId}
          onChange={(e) => setFilters((f) => ({ ...f, threadId: e.target.value }))}
          style={{ maxWidth: 320 }}
        />
        <Input
          placeholder="Filter by user ID"
          allowClear
          value={filters.userId}
          onChange={(e) => setFilters((f) => ({ ...f, userId: e.target.value }))}
          style={{ maxWidth: 320 }}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon style={{ marginBottom: 16 }} />}

      <BaseTable<ThreadGroup>
        rowKey="threadId"
        loading={loading}
        columns={columns}
        dataSource={groups}
        pageSize={20}
        reorderableColumns
        storageKey="admin-sessions-columns"
        onRow={(group) => ({
          onClick: () => navigate(`/admin/thread/${group.threadId}`),
          style: { cursor: "pointer" },
        })}
      />
    </>
  );
}
