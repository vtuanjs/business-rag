import { useState } from "react";
import { Alert, Flex, Tag, Tooltip, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import RefreshControl from "../../../components/common/RefreshControl";
import type { EvalRunStatus, EvalRunSummary } from "../../../lib/types";
import { useEvalRuns } from "../_logic/useEvalRuns";
import EvalRunDrawer from "./EvalRunDrawer";
import SessionDrawer from "./SessionDrawer";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// Pass/fail verdict for the whole run, derived from passed_count/total_count
// — distinct from Status (RUNNING/DONE/ERROR, the run's lifecycle) and from
// the raw "3/5" Passed count, so a scan down the column answers "did this run
// come out clean" without doing the division in your head.
function ResultTag({ run }: { run: EvalRunSummary }) {
  if (run.passed_count == null || run.total_count == null) {
    return <Typography.Text type="secondary">—</Typography.Text>;
  }
  if (run.total_count === 0) return <Typography.Text type="secondary">—</Typography.Text>;
  if (run.passed_count === run.total_count) return <Tag color="green">PASS</Tag>;
  if (run.passed_count === 0) return <Tag color="red">FAIL</Tag>;
  return <Tag color="gold">PARTIAL</Tag>;
}

// `case_ids` is `null` for a whole-suite run, one id for a single-case run
// (e.g. "solution-grade8-quadratic-factoring-only" — the common case, since
// most triggers narrow to one case) or several for a hand-picked subset. Case
// ids are human-readable slugs, not ULIDs, and can run long, so `first` is
// truncated via Typography's own `ellipsis` (a column-level `ellipsis: true`
// doesn't apply to a custom `render`, and left the copy icon pushed past the
// column's right edge) — full text still available via its tooltip + copy
// icon; only the "+N more" overflow needs its own tooltip. `width: 100%` (see
// IdCell) keeps that ellipsis measurement tied to the column's actual,
// resizable width instead of the last-rendered (possibly truncated) text.
function CaseCell({ caseIds }: { caseIds: string[] | null }) {
  if (!caseIds || caseIds.length === 0) {
    return <Typography.Text type="secondary">Whole suite</Typography.Text>;
  }
  const [first, ...rest] = caseIds;
  return (
    <Flex vertical gap={0} style={{ minWidth: 0 }}>
      <Typography.Text
        code
        copyable={{ text: first }}
        ellipsis={{ tooltip: first }}
        style={{ width: "100%", display: "block" }}
      >
        {first}
      </Typography.Text>
      {rest.length > 0 && (
        <Tooltip title={rest.join(", ")}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            +{rest.length} more
          </Typography.Text>
        </Tooltip>
      )}
    </Flex>
  );
}

// Run-level rollup for the Evaluation section (Langfuse's "Experiment runs").
// One row per triggered eval run (ai_tutor.api.admin.list_eval_runs); clicking
// a row opens EvalRunDrawer for the case-by-case breakdown, which in turn can
// hand off to SessionDrawer for a single case's session — same peek-not-navigate
// chain SpansTab uses (SpanDrawer -> SessionDrawer).
export default function EvalRunsTab() {
  const { items, hasMore, total, loading, error, offset, pageSize, goToPage, reload } =
    useEvalRuns();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [openSessionId, setOpenSessionId] = useState<string | null>(null);

  const columns: ColumnsType<EvalRunSummary> = [
    {
      title: "ID",
      dataIndex: "id",
      width: 270,
      render: (value: string) => <IdCell value={value} />,
    },
    {
      title: "Case",
      dataIndex: "case_ids",
      width: 260,
      render: (value: string[] | null) => <CaseCell caseIds={value} />,
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 110,
      render: (status: EvalRunStatus) => <Tag color={RUN_STATUS_COLORS[status]}>{status}</Tag>,
    },
    {
      title: "Result",
      key: "result",
      width: 100,
      render: (_: unknown, run: EvalRunSummary) => <ResultTag run={run} />,
    },
    {
      title: "Model",
      dataIndex: "model",
      width: 200,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Judge model",
      dataIndex: "judge_model",
      width: 200,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Passed",
      key: "passed",
      width: 90,
      align: "right",
      render: (_: unknown, run: EvalRunSummary) =>
        run.passed_count == null || run.total_count == null ? (
          <Typography.Text type="secondary">—</Typography.Text>
        ) : (
          <Typography.Text strong={run.passed_count === run.total_count}>
            {run.passed_count}/{run.total_count}
          </Typography.Text>
        ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Ended",
      dataIndex: "ended_at",
      width: 170,
      render: (value: string | null) => (value ? new Date(value).toLocaleString() : "—"),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Runs
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<EvalRunSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-eval-runs-columns"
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

      <EvalRunDrawer
        runId={selectedRunId}
        open={selectedRunId !== null}
        onClose={() => setSelectedRunId(null)}
        onOpenSession={(sessionId) => {
          setSelectedRunId(null);
          setOpenSessionId(sessionId);
        }}
      />
      <SessionDrawer
        sessionId={openSessionId}
        open={openSessionId !== null}
        onClose={() => setOpenSessionId(null)}
      />
    </Flex>
  );
}
