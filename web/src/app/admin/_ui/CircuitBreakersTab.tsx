import { Alert, Button, Flex, Popconfirm, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import RefreshControl from "../../../components/common/RefreshControl";
import type { CircuitBreakerSummary } from "../../../lib/types";
import { useCircuitBreakers } from "../_logic/useCircuitBreakers";

const STATE_COLORS: Record<string, string> = {
  closed: "green",
  open: "red",
  half_open: "gold",
};

export default function CircuitBreakersTab() {
  const { items, loading, error, resettingModelId, resetBreaker, reload } = useCircuitBreakers();

  const columns: ColumnsType<CircuitBreakerSummary> = [
    { title: "Model", dataIndex: "model_id", ellipsis: true },
    {
      title: "State",
      dataIndex: "state",
      width: 120,
      render: (state: string) => <Tag color={STATE_COLORS[state] ?? "default"}>{state}</Tag>,
    },
    {
      title: "Recent failures",
      dataIndex: "failure_count",
      width: 150,
      render: (failures: number, record) =>
        record.window_calls === 0 ? (
          <Typography.Text type="secondary">—</Typography.Text>
        ) : (
          `${failures}/${record.window_calls} (${Math.round(record.failure_rate * 100)}%)`
        ),
    },
    {
      title: "Opened at",
      dataIndex: "opened_at",
      width: 200,
      render: (value: string | null) =>
        value ? new Date(value).toLocaleString() : <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Retry in (s)",
      dataIndex: "retry_after_seconds",
      width: 120,
      render: (value: number | null, record) => {
        if (record.state === "closed") {
          return <Typography.Text type="secondary">—</Typography.Text>;
        }
        if (record.state === "half_open") {
          return <Typography.Text type="secondary">probing</Typography.Text>;
        }
        return value !== null ? Math.ceil(value) : <Typography.Text type="secondary">—</Typography.Text>;
      },
    },
    {
      title: "Action",
      key: "action",
      width: 140,
      render: (_, record) => (
        <Popconfirm
          title="Force this breaker closed?"
          description="The model will be tried again immediately."
          onConfirm={() => resetBreaker(record.model_id)}
          disabled={record.state === "closed"}
        >
          <Button
            size="small"
            disabled={record.state === "closed"}
            loading={resettingModelId === record.model_id}
          >
            Force Close
          </Button>
        </Popconfirm>
      ),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Circuit Breakers
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>
      <Typography.Text type="secondary">
        Per-model provider health across every model this app's fallback chains can use.
        Unattempted models default to CLOSED.
      </Typography.Text>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<CircuitBreakerSummary>
        rowKey="model_id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-circuit-breakers-columns"
      />
    </Flex>
  );
}
