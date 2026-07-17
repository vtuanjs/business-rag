import { Alert, Descriptions, Drawer, Empty, Flex, Spin, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import RefreshControl from "../../../components/common/RefreshControl";
import type { EvalRunStatus, RetrievalEvalCaseResultSummary } from "../../../lib/types";
import { useRetrievalEvalRunDetail } from "../_logic/useRetrievalEvalRunDetail";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// Metric keys are dynamic (recall@k etc. depend on the run's k_values), so the
// per-case metric columns are derived from the data rather than hardcoded.
function metricKeys(results: RetrievalEvalCaseResultSummary[]): string[] {
  const keys = new Set<string>();
  for (const r of results) for (const k of Object.keys(r.metrics)) keys.add(k);
  return [...keys].sort();
}

function ConfigTags({ config }: { config: Record<string, unknown> }) {
  const entries = Object.entries(config);
  if (entries.length === 0) {
    return <Typography.Text type="secondary">Server defaults (no overrides)</Typography.Text>;
  }
  return (
    <Flex wrap gap={4}>
      {entries.map(([k, v]) => (
        <Tag key={k} color="blue">
          {k}={String(v)}
        </Tag>
      ))}
    </Flex>
  );
}

// Side-panel "peek" for one retrieval eval run — same peek-not-navigate UX as
// EvalRunDrawer. Shows the config snapshot (what was A/B'd), the aggregate IR
// metrics, and the per-case retrieved ids + metrics.
export default function RetrievalEvalRunDrawer({
  runId,
  open,
  onClose,
}: {
  runId: string | null;
  open: boolean;
  onClose: () => void;
}) {
  const { detail, loading, error, reload } = useRetrievalEvalRunDetail(runId, open);

  const results = detail?.results ?? [];
  const columns: ColumnsType<RetrievalEvalCaseResultSummary> = [
    { title: "Case", dataIndex: "case_id", width: 160, ellipsis: true },
    { title: "Query", dataIndex: "query", ellipsis: true },
    {
      title: "Retrieved",
      dataIndex: "retrieved",
      width: 240,
      render: (ids: string[]) =>
        ids.length ? (
          <Typography.Text code ellipsis={{ tooltip: ids.join(", ") }} style={{ width: "100%" }}>
            {ids.join(", ")}
          </Typography.Text>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    ...metricKeys(results).map((key) => ({
      title: key,
      key,
      width: 100,
      align: "right" as const,
      render: (_: unknown, row: RetrievalEvalCaseResultSummary) =>
        row.metrics[key] == null ? "—" : row.metrics[key].toFixed(3),
    })),
  ];

  return (
    <Drawer
      title="Retrieval eval run"
      width={1100}
      open={open}
      onClose={onClose}
      extra={<RefreshControl onRefresh={reload} loading={loading} />}
    >
      {error && <Alert type="error" message={error} showIcon style={{ marginBottom: 16 }} />}
      {loading && !detail ? (
        <Flex justify="center" style={{ padding: 48 }}>
          <Spin />
        </Flex>
      ) : !detail ? (
        <Empty description="No run selected" />
      ) : (
        <Flex vertical gap={16}>
          <Descriptions size="small" column={2} bordered>
            <Descriptions.Item label="Dataset">
              {detail.suite_name ?? <Typography.Text type="secondary">—</Typography.Text>}
            </Descriptions.Item>
            <Descriptions.Item label="Status">
              <Tag color={RUN_STATUS_COLORS[detail.status]}>{detail.status}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="Scored">
              {detail.scored_count ?? "—"} / {detail.total_count ?? "—"}
              {detail.skipped_count ? ` (${detail.skipped_count} unlabelled, skipped)` : ""}
            </Descriptions.Item>
            <Descriptions.Item label="k values">{detail.k_values.join(", ")}</Descriptions.Item>
            <Descriptions.Item label="Started">
              {new Date(detail.started_at).toLocaleString()}
            </Descriptions.Item>
            <Descriptions.Item label="Ended">
              {detail.ended_at ? new Date(detail.ended_at).toLocaleString() : "—"}
            </Descriptions.Item>
            <Descriptions.Item label="Config" span={2}>
              <ConfigTags config={detail.config as Record<string, unknown>} />
            </Descriptions.Item>
          </Descriptions>

          <div>
            <Typography.Title level={5}>Aggregate</Typography.Title>
            {Object.keys(detail.aggregate).length === 0 ? (
              <Typography.Text type="secondary">
                No aggregate yet — the run hasn&apos;t finished.
              </Typography.Text>
            ) : (
              <Descriptions size="small" column={4} bordered>
                {Object.entries(detail.aggregate)
                  .sort(([a], [b]) => a.localeCompare(b))
                  .map(([key, value]) => (
                    <Descriptions.Item key={key} label={key}>
                      {value.toFixed(3)}
                    </Descriptions.Item>
                  ))}
              </Descriptions>
            )}
          </div>

          <div>
            <Typography.Title level={5}>Cases</Typography.Title>
            <Table<RetrievalEvalCaseResultSummary>
              rowKey="id"
              size="small"
              columns={columns}
              dataSource={results}
              pagination={false}
              scroll={{ x: "max-content" }}
            />
          </div>
        </Flex>
      )}
    </Drawer>
  );
}
