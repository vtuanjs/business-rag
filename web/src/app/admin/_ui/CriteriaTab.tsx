import { useState } from "react";
import { Alert, Flex, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import RefreshControl from "../../../components/common/RefreshControl";
import type { CriterionInfo, EvalCaseType } from "../../../lib/types";
import { useCriteria } from "../_logic/useCriteria";
import CriterionDetailDrawer from "./CriterionDetailDrawer";

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// Synced criteria catalog (`just sync-criteria`, evals.runner.Criterion) —
// lists every criterion in the fixed vocabulary; click a row to see its
// full description/threshold in a Drawer.
export default function CriteriaTab() {
  const { criteria, loading, error, reload } = useCriteria();
  const [openCriterion, setOpenCriterion] = useState<CriterionInfo | null>(null);

  const columns: ColumnsType<CriterionInfo> = [
    {
      title: "Name",
      dataIndex: "name",
      render: (value: string) => <span style={{ fontFamily: "monospace" }}>{value}</span>,
    },
    {
      title: "Type",
      dataIndex: "case_type",
      width: 140,
      render: (caseType: EvalCaseType) => (
        <Tag color={CASE_TYPE_COLORS[caseType]}>{CASE_TYPE_LABELS[caseType]}</Tag>
      ),
    },
    {
      title: "Description",
      dataIndex: "description",
      ellipsis: true,
    },
    {
      title: "Threshold",
      dataIndex: "threshold",
      width: 110,
      render: (value: number | null) => (value != null ? value.toFixed(2) : "—"),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex justify="space-between" align="center">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Criteria
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>
      {error && <Alert type="error" message={error} showIcon />}
      <Table<CriterionInfo>
        rowKey="name"
        columns={columns}
        dataSource={criteria}
        loading={loading}
        pagination={false}
        onRow={(record) => ({
          onClick: () => setOpenCriterion(record),
          style: { cursor: "pointer" },
        })}
      />
      <CriterionDetailDrawer criterion={openCriterion} onClose={() => setOpenCriterion(null)} />
    </Flex>
  );
}
