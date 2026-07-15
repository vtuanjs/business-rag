import { Alert, Flex, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate } from "react-router-dom";
import BaseTable from "../../../components/common/BaseTable";
import type { EscalationStatus, EscalationSummary } from "../../../lib/types";
import { useEscalations } from "../_logic/useEscalations";
import { STATUS_COLORS, STATUS_OPTIONS } from "./constants";

export default function EscalationsTab() {
  const navigate = useNavigate();
  const {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize,
    filters,
    setStatusFilter,
    setSourceFilter,
    goToPage,
  } = useEscalations();

  const columns: ColumnsType<EscalationSummary> = [
    {
      title: "Status",
      dataIndex: "status",
      width: 130,
      render: (status: EscalationStatus) => <Tag color={STATUS_COLORS[status]}>{status}</Tag>,
    },
    {
      title: "Name",
      dataIndex: "name",
      width: 200,
      render: (name: string | null) =>
        name || <Typography.Text type="secondary">—</Typography.Text>,
    },
    { title: "Question", dataIndex: "question", ellipsis: true },
    { title: "Source", dataIndex: "source", width: 120 },
    { title: "Domain", dataIndex: "tool_domain", width: 130 },
    {
      title: "Created",
      dataIndex: "created_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Escalations
      </Typography.Title>

      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder="Filter by status"
          style={{ minWidth: 180 }}
          value={filters.status ?? undefined}
          options={STATUS_OPTIONS}
          onChange={(value) => setStatusFilter((value as EscalationStatus) ?? null)}
        />
        <Select
          allowClear
          placeholder="Filter by source"
          style={{ minWidth: 180 }}
          value={filters.source ?? undefined}
          options={[{ value: "ai_tutor", label: "ai_tutor" }]}
          onChange={(value) => setSourceFilter((value as string) ?? null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<EscalationSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-escalations-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          total,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => navigate(`/admin/escalations/${record.id}`),
          style: { cursor: "pointer" },
        })}
      />
    </Flex>
  );
}
