import { useState } from "react";
import { Alert, Flex, Input, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { ToolSummary } from "../../../lib/types";
import { useTools } from "../_logic/useTools";
import { useToolDomains } from "../_logic/useToolDomains";
import ToolDetailDrawer from "./ToolDetailDrawer";

// Read-only browser for the synced tool catalog (`just sync-tools`) —
// tools.TOOL_REGISTRY stays the runtime source of truth (2-layer tool
// routing, ADR 0002); editing a tool is still a code change + resync, not
// done here.
export default function ToolsTab() {
  const {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize,
    filters,
    setDomainFilter,
    setSearchFilter,
    goToPage,
  } = useTools();
  const { domains } = useToolDomains();
  const [openName, setOpenName] = useState<string | null>(null);

  const columns: ColumnsType<ToolSummary> = [
    { title: "Name", dataIndex: "name", width: 220 },
    {
      title: "Domain",
      dataIndex: "domain_id",
      width: 140,
      render: (value: string) => <Tag>{value}</Tag>,
    },
    { title: "Description", dataIndex: "description", ellipsis: true },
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
        Tools
      </Typography.Title>

      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder="Filter by domain"
          style={{ minWidth: 180 }}
          value={filters.domainId ?? undefined}
          options={domains.map((domain) => ({ value: domain.id, label: domain.id }))}
          onChange={(value) => setDomainFilter((value as string) ?? null)}
        />
        <Input.Search
          allowClear
          placeholder="Search name or description"
          style={{ minWidth: 260 }}
          defaultValue={filters.search ?? undefined}
          onSearch={(value) => setSearchFilter(value.trim() || null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<ToolSummary>
        rowKey="name"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-tools-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          total,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setOpenName(record.name),
          style: { cursor: "pointer" },
        })}
      />

      <ToolDetailDrawer name={openName} onClose={() => setOpenName(null)} />
    </Flex>
  );
}
