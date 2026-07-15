import { useState } from "react";
import { Alert, Flex, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { PromptSummary } from "../../../lib/types";
import { usePrompts } from "../_logic/usePrompts";
import PromptDetailDrawer from "./PromptDetailDrawer";

// Read-only browser for the synced prompt catalog (`just sync-prompts`) —
// data/prompts/*.yaml stays the runtime source of truth (ADR 0009); editing
// a prompt is still a file change + resync + restart, not done here.
export default function PromptsTab() {
  const { prompts, loading, error } = usePrompts();
  const [openName, setOpenName] = useState<string | null>(null);

  const columns: ColumnsType<PromptSummary> = [
    { title: "Name", dataIndex: "name", width: 160 },
    { title: "Description", dataIndex: "description", ellipsis: true },
    {
      title: "Content hash",
      dataIndex: "content_hash",
      width: 140,
      render: (value: string) => (
        <Typography.Text style={{ fontFamily: "monospace", fontSize: 12 }}>
          {value.slice(0, 8)}…
        </Typography.Text>
      ),
    },
    {
      title: "Last synced",
      dataIndex: "synced_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Prompts
      </Typography.Title>
      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<PromptSummary>
        rowKey="name"
        loading={loading}
        columns={columns}
        dataSource={prompts}
        reorderableColumns
        storageKey="admin-prompts-columns"
        onRow={(record) => ({
          onClick: () => setOpenName(record.name),
          style: { cursor: "pointer" },
        })}
      />

      <PromptDetailDrawer name={openName} onClose={() => setOpenName(null)} />
    </Flex>
  );
}
