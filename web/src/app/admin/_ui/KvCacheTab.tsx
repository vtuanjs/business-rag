import { Alert, Button, Flex, Popconfirm, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import RefreshControl from "../../../components/common/RefreshControl";
import type { KVCacheEntrySummary } from "../../../lib/types";
import { useKvCache } from "../_logic/useKvCache";

export default function KvCacheTab() {
  const {
    items,
    loading,
    error,
    unavailable,
    hasNextPage,
    hasPrevPage,
    goToNextPage,
    goToFirstPage,
    deleteEntry,
    clearAll,
    reload,
  } = useKvCache();

  const columns: ColumnsType<KVCacheEntrySummary> = [
    {
      title: "Key",
      dataIndex: "key",
      width: 320,
      render: (value: string) => (
        <Typography.Text style={{ fontFamily: "monospace", fontSize: 12 }}>
          {value}
        </Typography.Text>
      ),
    },
    {
      title: "Cached reply",
      dataIndex: "value_preview",
      ellipsis: true,
    },
    {
      title: "TTL (s)",
      dataIndex: "ttl_seconds",
      width: 100,
      render: (value: number | null) => value ?? <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Action",
      key: "action",
      width: 100,
      render: (_, record) => (
        <Popconfirm title="Revoke this cached reply?" onConfirm={() => deleteEntry(record.key)}>
          <Button size="small" danger>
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
          KV Cache
        </Typography.Title>
        <Flex gap={8}>
          <RefreshControl onRefresh={reload} loading={loading} />
          <Popconfirm title="Revoke every cached reply?" onConfirm={clearAll}>
            <Button danger disabled={unavailable}>
              Revoke All
            </Button>
          </Popconfirm>
        </Flex>
      </Flex>
      <Typography.Text type="secondary">
        Redis exact-match reply cache — a hit means this exact question/model/temperature was
        already answered.
      </Typography.Text>

      {unavailable && (
        <Alert
          type="info"
          message="KV cache is not configured (REDIS_URL unset)"
          showIcon
        />
      )}
      {error && <Alert type="error" message={error} showIcon />}

      {!unavailable && (
        <>
          <BaseTable<KVCacheEntrySummary>
            rowKey="key"
            loading={loading}
            columns={columns}
            dataSource={items}
            reorderableColumns
            storageKey="admin-kv-cache-columns"
          />
          <Flex justify="flex-end" gap={8}>
            <Button size="small" disabled={!hasPrevPage} onClick={goToFirstPage}>
              First page
            </Button>
            <Button size="small" disabled={!hasNextPage} onClick={goToNextPage}>
              Next page
            </Button>
          </Flex>
        </>
      )}
    </Flex>
  );
}
