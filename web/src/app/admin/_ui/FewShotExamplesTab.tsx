import { useState } from "react";
import { Alert, Flex, Input, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { FewShotExampleSummary } from "../../../lib/types";
import type { CoverageFilter } from "../_logic/useFewShotExamples";
import { useFewShotExamples } from "../_logic/useFewShotExamples";
import FewShotExampleDetailDrawer from "./FewShotExampleDetailDrawer";

const COVERAGE_OPTIONS: { value: CoverageFilter; label: string }[] = [
  { value: "all", label: "Any" },
  { value: "yes", label: "Has it" },
  { value: "no", label: "Missing" },
];

// Read-only browser for the synced few-shot example bank
// (`just sync-examples`) — data/few_shot_examples/*/*.yaml stays the runtime
// source of truth; editing an example is still a file change + resync, not
// done here.
export default function FewShotExamplesTab() {
  const {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize,
    filters,
    setHasHintFilter,
    setHasSolutionFilter,
    setSearchFilter,
    goToPage,
  } = useFewShotExamples();
  const [openKey, setOpenKey] = useState<string | null>(null);

  const columns: ColumnsType<FewShotExampleSummary> = [
    { title: "Key", dataIndex: "key", width: 220 },
    { title: "Question", dataIndex: "question", ellipsis: true },
    {
      title: "Covers",
      key: "covers",
      width: 160,
      render: (_, record) => (
        <Flex gap={4}>
          {record.has_hint && <Tag color="blue">hint</Tag>}
          {record.has_solution && <Tag color="green">solution</Tag>}
        </Flex>
      ),
    },
    {
      title: "Last updated",
      dataIndex: "updated_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Few-shot examples
      </Typography.Title>

      <Flex gap={12} wrap="wrap" align="center">
        <Flex gap={4} align="center">
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            Hint
          </Typography.Text>
          <Select
            style={{ minWidth: 110 }}
            value={filters.hasHint}
            options={COVERAGE_OPTIONS}
            onChange={(value) => setHasHintFilter(value as CoverageFilter)}
          />
        </Flex>
        <Flex gap={4} align="center">
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            Solution
          </Typography.Text>
          <Select
            style={{ minWidth: 110 }}
            value={filters.hasSolution}
            options={COVERAGE_OPTIONS}
            onChange={(value) => setHasSolutionFilter(value as CoverageFilter)}
          />
        </Flex>
        <Input.Search
          allowClear
          placeholder="Search key or question"
          style={{ minWidth: 260 }}
          defaultValue={filters.search ?? undefined}
          onSearch={(value) => setSearchFilter(value.trim() || null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<FewShotExampleSummary>
        rowKey="key"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-few-shot-examples-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          total,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setOpenKey(record.key),
          style: { cursor: "pointer" },
        })}
      />

      <FewShotExampleDetailDrawer exampleKey={openKey} onClose={() => setOpenKey(null)} />
    </Flex>
  );
}
