import { Alert, Button, Descriptions, Drawer, Flex, Spin, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import type { EvalCaseResultSummary, EvalRunStatus } from "../../../lib/types";
import { useEvalRunDetail } from "../_logic/useEvalRunDetail";
import RefreshControl from "../../../components/common/RefreshControl";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// Side-panel "peek" for one eval run — same peek-not-navigate UX as
// SpanDrawer/SessionDrawer. Shows the run's own metadata plus its per-case
// results; clicking a case row with a session opens the full session via
// `onOpenSession`, mirroring how SpanDrawer hands off to SessionDrawer.
export default function EvalRunDrawer({
  runId,
  open,
  onClose,
  onOpenSession,
}: {
  runId: string | null;
  open: boolean;
  onClose: () => void;
  onOpenSession: (sessionId: string) => void;
}) {
  const { detail, loading, error, reload } = useEvalRunDetail(runId, open);

  const columns: ColumnsType<EvalCaseResultSummary> = [
    { title: "Case", dataIndex: "case_id", ellipsis: true },
    {
      title: "Passed",
      dataIndex: "passed",
      width: 90,
      render: (passed: boolean | null) =>
        passed == null ? (
          <Tag>PENDING</Tag>
        ) : (
          <Tag color={passed ? "green" : "red"}>{passed ? "PASS" : "FAIL"}</Tag>
        ),
    },
    {
      title: "Model",
      dataIndex: "model",
      width: 180,
      ellipsis: true,
      render: (value: string | null) => value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Duration",
      dataIndex: "duration_ms",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Session",
      dataIndex: "session_id",
      width: 110,
      render: (value: string | null) =>
        value ? (
          <Button type="link" style={{ padding: 0, height: "auto" }} onClick={() => onOpenSession(value)}>
            View session
          </Button>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Notes",
      dataIndex: "notes",
      ellipsis: true,
      render: (value: string | null) => value || <Typography.Text type="secondary">—</Typography.Text>,
    },
  ];

  return (
    <Drawer
      title="Eval run"
      open={open}
      onClose={onClose}
      width={720}
      extra={<RefreshControl onRefresh={reload} loading={loading} disabled={!open} />}
    >
      {loading && !detail && (
        <Flex align="center" justify="center" style={{ minHeight: 300 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && (
        <Flex vertical gap={16}>
          <Descriptions bordered column={2} size="small">
            <Descriptions.Item label="ID" span={2}>
              <Typography.Text copyable={{ text: detail.id }}>{detail.id}</Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Suite" span={2}>
              <Flex align="center" gap={8}>
                <Typography.Text strong>{detail.suite_name ?? "—"}</Typography.Text>
                <Typography.Text type="secondary" code copyable={{ text: detail.suite_id }}>
                  {detail.suite_id}
                </Typography.Text>
              </Flex>
            </Descriptions.Item>
            <Descriptions.Item label="Status">
              <Tag color={RUN_STATUS_COLORS[detail.status]}>{detail.status}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="Passed">
              {detail.passed_count == null || detail.total_count == null
                ? "—"
                : `${detail.passed_count}/${detail.total_count}`}
            </Descriptions.Item>
            <Descriptions.Item label="Model">{detail.model ?? "—"}</Descriptions.Item>
            <Descriptions.Item label="Judge model">{detail.judge_model ?? "—"}</Descriptions.Item>
            <Descriptions.Item label="Started">
              {new Date(detail.started_at).toLocaleString()}
            </Descriptions.Item>
            <Descriptions.Item label="Ended">
              {detail.ended_at ? new Date(detail.ended_at).toLocaleString() : "—"}
            </Descriptions.Item>
          </Descriptions>

          {Object.keys(detail.criterion_means).length > 0 && (
            <>
              <Typography.Title level={5} style={{ margin: 0 }}>
                Criterion means
              </Typography.Title>
              <Descriptions bordered size="small" column={2}>
                {Object.entries(detail.criterion_means).map(([key, value]) => (
                  <Descriptions.Item key={key} label={key}>
                    {value.toFixed(2)}
                  </Descriptions.Item>
                ))}
              </Descriptions>
            </>
          )}

          <Typography.Title level={5} style={{ margin: 0 }}>
            Cases ({detail.results.length})
          </Typography.Title>
          <Table<EvalCaseResultSummary>
            rowKey="id"
            size="small"
            columns={columns}
            dataSource={detail.results}
            pagination={false}
          />
        </Flex>
      )}
    </Drawer>
  );
}
