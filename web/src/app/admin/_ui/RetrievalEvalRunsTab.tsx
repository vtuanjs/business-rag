import { useState } from "react";
import { Alert, Flex, Tag, Tooltip, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import RefreshControl from "../../../components/common/RefreshControl";
import type { EvalRunStatus, RetrievalEvalRunSummary } from "../../../lib/types";
import { useRetrievalEvalRuns } from "../_logic/useRetrievalEvalRuns";
import RetrievalEvalRunDrawer from "./RetrievalEvalRunDrawer";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// The headline metrics for a scan down the runs list. Kept to three: the rest
// are one click away in the drawer, and a run's k_values decide which recall@k
// keys actually exist — so these render "—" when the run used other cutoffs.
const HEADLINE_METRICS = ["recall@5", "mrr", "ndcg@10"];

function MetricCell({ value }: { value: number | undefined }) {
  if (value == null) return <Typography.Text type="secondary">—</Typography.Text>;
  return <Typography.Text>{value.toFixed(3)}</Typography.Text>;
}

// The config overrides this run used — the whole point of the list view is
// comparing two runs of the same dataset whose configs differ, so this has to
// be visible without opening the drawer.
function ConfigCell({ config }: { config: Record<string, unknown> }) {
  const entries = Object.entries(config);
  if (entries.length === 0) {
    return <Typography.Text type="secondary">defaults</Typography.Text>;
  }
  const label = entries.map(([k, v]) => `${k}=${v}`).join(", ");
  return (
    <Tooltip title={label}>
      <Typography.Text ellipsis style={{ width: "100%", display: "block" }}>
        {label}
      </Typography.Text>
    </Tooltip>
  );
}

// Run-level rollup for retrieval evals (ADR 0018). One row per triggered run;
// clicking a row opens the drawer for the config snapshot, aggregate metrics,
// and per-case breakdown — same peek-not-navigate chain as EvalRunsTab.
export default function RetrievalEvalRunsTab() {
  const { items, hasMore, total, loading, error, offset, pageSize, goToPage, reload } =
    useRetrievalEvalRuns();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const columns: ColumnsType<RetrievalEvalRunSummary> = [
    {
      title: "ID",
      dataIndex: "id",
      width: 270,
      render: (value: string) => <IdCell value={value} />,
    },
    { title: "Dataset", dataIndex: "suite_name", width: 160, ellipsis: true },
    {
      title: "Status",
      dataIndex: "status",
      width: 110,
      render: (status: EvalRunStatus) => <Tag color={RUN_STATUS_COLORS[status]}>{status}</Tag>,
    },
    {
      title: "Config",
      dataIndex: "config",
      width: 240,
      render: (config: Record<string, unknown>) => <ConfigCell config={config} />,
    },
    ...HEADLINE_METRICS.map((key) => ({
      title: key,
      key,
      width: 100,
      align: "right" as const,
      render: (_: unknown, run: RetrievalEvalRunSummary) => (
        <MetricCell value={run.aggregate[key]} />
      ),
    })),
    {
      title: "Scored",
      key: "scored",
      width: 90,
      align: "right",
      render: (_: unknown, run: RetrievalEvalRunSummary) =>
        run.scored_count == null ? (
          <Typography.Text type="secondary">—</Typography.Text>
        ) : (
          <Typography.Text>
            {run.scored_count}/{run.total_count ?? "?"}
          </Typography.Text>
        ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Retrieval runs
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<RetrievalEvalRunSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-retrieval-eval-runs-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          total,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setSelectedRunId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <RetrievalEvalRunDrawer
        runId={selectedRunId}
        open={selectedRunId !== null}
        onClose={() => setSelectedRunId(null)}
      />
    </Flex>
  );
}
