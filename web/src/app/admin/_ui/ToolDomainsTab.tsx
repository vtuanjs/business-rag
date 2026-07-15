import { useMemo, useState } from "react";
import { Alert, Flex, Input, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { ToolDomainSummary } from "../../../lib/types";
import { useToolDomains } from "../_logic/useToolDomains";
import ToolDomainDetailDrawer from "./ToolDomainDetailDrawer";

// Read-only browser for the synced tool-domain catalog (`just sync-tools`) —
// the Layer-1 taxonomy the 2-layer tool router classifies into (ADR 0002).
// tools.TOOL_DOMAIN_DESCRIPTIONS stays the runtime source of truth.
export default function ToolDomainsTab() {
  const { domains, loading, error } = useToolDomains();
  const [openId, setOpenId] = useState<string | null>(null);
  // Filtered client-side, unlike Tools/Examples: the whole catalog is a
  // handful of rows already fully loaded (useToolDomains has no pagination),
  // so a server round-trip would be pure overhead.
  const [search, setSearch] = useState("");

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return domains;
    return domains.filter(
      (domain) =>
        domain.id.toLowerCase().includes(query) ||
        domain.description.toLowerCase().includes(query)
    );
  }, [domains, search]);

  const columns: ColumnsType<ToolDomainSummary> = [
    { title: "Domain", dataIndex: "id", width: 160 },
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
        Tool domains
      </Typography.Title>

      <Input.Search
        allowClear
        placeholder="Search domain or description"
        style={{ maxWidth: 320 }}
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<ToolDomainSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={filtered}
        reorderableColumns
        storageKey="admin-tool-domains-columns"
        onRow={(record) => ({
          onClick: () => setOpenId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <ToolDomainDetailDrawer domainId={openId} onClose={() => setOpenId(null)} />
    </Flex>
  );
}
