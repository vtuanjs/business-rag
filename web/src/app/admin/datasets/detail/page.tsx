import { useState } from "react";
import { Alert, Button, Flex, Tag, Typography } from "antd";
import { useNavigate, useParams } from "react-router-dom";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../../components/common/BaseTable";
import RefreshControl from "../../../../components/common/RefreshControl";
import type { EvalCaseSummary, EvalCaseType } from "../../../../lib/types";
import { useEvalSuites } from "../../_logic/useEvalSuites";
import { useSuiteCases } from "../../_logic/useSuiteCases";
import EvalCaseDetailDrawer from "../../_ui/EvalCaseDetailDrawer";

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// One dataset's full case list — opened from a row click in DatasetsTab.
// Click a case row to see its full detail (question, expected answer/tool,
// criteria) in a Drawer.
export default function DatasetDetailPage() {
  const { suiteId = "" } = useParams();
  const navigate = useNavigate();
  const { suites } = useEvalSuites();
  const { cases, loading, error, reload } = useSuiteCases(suiteId);
  const [openCase, setOpenCase] = useState<EvalCaseSummary | null>(null);

  const suite = suites.find((s) => s.id === suiteId) ?? null;

  const columns: ColumnsType<EvalCaseSummary> = [
    { title: "Case", dataIndex: "case_id", width: 300, ellipsis: true },
    { title: "Task", dataIndex: "task", width: 100 },
    { title: "Question", dataIndex: "question", width: 420, ellipsis: true },
    {
      title: "Criteria",
      dataIndex: "criteria",
      width: 260,
      render: (criteria: string[]) => (
        <Flex wrap="wrap" gap={4}>
          {criteria.map((c) => (
            <Tag key={c} style={{ marginInlineEnd: 0 }}>
              {c}
            </Tag>
          ))}
        </Flex>
      ),
    },
    {
      title: "Type",
      dataIndex: "case_type",
      width: 110,
      render: (caseType: EvalCaseType) => (
        <Tag color={CASE_TYPE_COLORS[caseType]}>{CASE_TYPE_LABELS[caseType]}</Tag>
      ),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          {suite ? suite.name : "Dataset"}
        </Typography.Title>
        <Flex gap={8}>
          <RefreshControl onRefresh={reload} loading={loading} />
          <Button onClick={() => navigate("/admin/datasets")}>Back to list</Button>
        </Flex>
      </Flex>
      {suite?.description && <Typography.Text type="secondary">{suite.description}</Typography.Text>}
      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<EvalCaseSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={cases}
        pageSize={20}
        reorderableColumns
        storageKey="admin-dataset-cases-columns"
        onRow={(record) => ({
          onClick: () => setOpenCase(record),
          style: { cursor: "pointer" },
        })}
      />

      <EvalCaseDetailDrawer eCase={openCase} onClose={() => setOpenCase(null)} />
    </Flex>
  );
}
