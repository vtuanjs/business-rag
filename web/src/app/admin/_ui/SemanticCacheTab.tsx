import { useState } from "react";
import { Alert, Button, Flex, Popconfirm, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import RefreshControl from "../../../components/common/RefreshControl";
import type { SemanticCacheEntrySummary } from "../../../lib/types";
import { useSemanticCache } from "../_logic/useSemanticCache";
import SemanticCacheEntryDrawer from "./SemanticCacheEntryDrawer";

export default function SemanticCacheTab() {
  const {
    items,
    hasMore,
    total,
    loading,
    error,
    offset,
    pageSize,
    goToPage,
    deleteEntry,
    clearAll,
    reload,
  } = useSemanticCache();
  const [openId, setOpenId] = useState<string | null>(null);

  const columns: ColumnsType<SemanticCacheEntrySummary> = [
    { title: "Namespace", dataIndex: "namespace", width: 200, ellipsis: true },
    {
      title: "Question",
      dataIndex: "question",
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Source ref",
      dataIndex: "source_ref",
      width: 200,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    { title: "Payload preview", dataIndex: "payload_preview", ellipsis: true },
    {
      title: "Created",
      dataIndex: "created_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Action",
      key: "action",
      width: 100,
      render: (_, record) => (
        <Popconfirm
          title="Revoke this cached entry?"
          onConfirm={() => deleteEntry(record.id)}
        >
          <Button size="small" danger onClick={(e) => e.stopPropagation()}>
            Revoke
          </Button>
        </Popconfirm>
      ),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Semantic Cache
        </Typography.Title>
        <Flex gap={8}>
          <RefreshControl onRefresh={reload} loading={loading} />
          <Popconfirm title="Revoke every entry?" onConfirm={clearAll}>
            <Button danger>Revoke All</Button>
          </Popconfirm>
        </Flex>
      </Flex>
      <Typography.Text type="secondary">
        Embedding-similarity reply cache used by escalation — a hit serves a previously generated
        answer for a similar (not identical) question.
      </Typography.Text>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<SemanticCacheEntrySummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-semantic-cache-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          total,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setOpenId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <SemanticCacheEntryDrawer entryId={openId} onClose={() => setOpenId(null)} />
    </Flex>
  );
}
