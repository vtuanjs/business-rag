import { useState } from "react";
import { Alert, Button, Descriptions, Flex, Spin, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate, useParams } from "react-router-dom";
import type { SessionSummary } from "../../../../lib/types";
import { useThreadDetail } from "../../_logic/useThreadSessions";
import SessionDrawer from "../../_ui/SessionDrawer";
import RefreshControl from "../../../../components/common/RefreshControl";
import { SESSION_KIND_COLORS, useSpanKindLabel } from "../../_logic/spanLabels";

// Full page for one conversation (Langfuse's Session detail): every session
// (turn) in the thread, each clickable into a Drawer (SessionDrawer) with that
// session's own span/score waterfall — no further page navigation.
export default function ThreadDetailPage() {
  const { threadId = "" } = useParams();
  const navigate = useNavigate();
  const { group, loading, error, reload } = useThreadDetail(threadId);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const spanKindLabel = useSpanKindLabel();

  if (loading && !group) {
    return (
      <Flex align="center" justify="center" style={{ minHeight: 400 }}>
        <Spin size="large" />
      </Flex>
    );
  }

  if (!group) {
    return (
      <Flex vertical gap={16} style={{ maxWidth: 1100, margin: "0 auto" }}>
        <Alert type="error" message={error || "Session not found"} showIcon />
        <Button onClick={() => navigate("/admin/thread")}>Back to list</Button>
      </Flex>
    );
  }

  const columns: ColumnsType<SessionSummary> = [
    {
      title: "Kind",
      dataIndex: "kind",
      width: 110,
      render: (kind: string) => (
        <Tag color={SESSION_KIND_COLORS[kind] ?? "default"}>{spanKindLabel(kind)}</Tag>
      ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    { title: "Spans", dataIndex: "span_count", width: 90 },
    {
      title: "Cost",
      dataIndex: "total_cost_usd",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Tokens",
      dataIndex: "total_tokens",
      width: 100,
      render: (value: number | null) => value ?? "—",
    },
  ];

  return (
    <Flex vertical gap={16} style={{ maxWidth: 1200, margin: "0 auto" }}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Thread
        </Typography.Title>
        <Flex gap={8}>
          <RefreshControl onRefresh={reload} loading={loading} />
          <Button onClick={() => navigate("/admin/thread")}>Back to list</Button>
        </Flex>
      </Flex>

      <Descriptions bordered column={2} size="small">
        <Descriptions.Item label="Thread">
          <Typography.Text code>{group.threadId}</Typography.Text>
        </Descriptions.Item>
        <Descriptions.Item label="User">{group.userId ?? "—"}</Descriptions.Item>
        <Descriptions.Item label="Sessions">{group.turns.length}</Descriptions.Item>
        <Descriptions.Item label="Last activity">
          {new Date(group.lastActivity).toLocaleString()}
        </Descriptions.Item>
        <Descriptions.Item label="Total cost">
          {group.totalCostUsd == null ? "—" : `$${group.totalCostUsd.toFixed(4)}`}
        </Descriptions.Item>
        <Descriptions.Item label="Total tokens">{group.totalTokens ?? "—"}</Descriptions.Item>
      </Descriptions>

      <Typography.Title level={5} style={{ margin: 0 }}>
        Sessions ({group.turns.length})
      </Typography.Title>
      <Table<SessionSummary>
        rowKey="id"
        columns={columns}
        dataSource={group.turns}
        pagination={false}
        onRow={(turn) => ({
          onClick: () => setSelectedSessionId(turn.id),
          style: { cursor: "pointer" },
        })}
      />

      <SessionDrawer
        sessionId={selectedSessionId}
        open={selectedSessionId !== null}
        onClose={() => setSelectedSessionId(null)}
      />
    </Flex>
  );
}
