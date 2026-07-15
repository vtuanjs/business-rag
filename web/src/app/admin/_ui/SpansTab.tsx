import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, Flex, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import RefreshControl from "../../../components/common/RefreshControl";
import type { SpanSummary } from "../../../lib/types";
import { type SpanKindFilter, useSpans } from "../_logic/useSpans";
import { useSpanKindLabel, useOutcomeLabel, SPAN_KIND_COLORS } from "../_logic/spanLabels";
import SpanDrawer from "./SpanDrawer";
import SessionDrawer from "./SessionDrawer";

const KIND_FILTER_VALUES: SpanKindFilter[] = [
  "FLOW_METHOD",
  "TOOL",
  "TOOL_DOMAIN",
  "MODEL_ATTEMPT",
  "GATEWAY_CALL",
  "KV_CACHE_HIT",
  "SEMANTIC_CACHE_HIT",
  "AI_TOOL_DOMAIN_EXEMPLARS",
  "AI_TOOL_EXEMPLARS",
  "FEW_SHOT_EXEMPLARS",
];

// Flat, cross-session observation list — Langfuse's "Tracing" table. One row
// per span (not per session); clicking a row opens a Drawer (SpanDrawer) with
// its full input/output, same peek-not-navigate UX Langfuse uses.
export default function SpansTab() {
  const {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize,
    filters,
    setKindFilter,
    goToPage,
    reload,
  } = useSpans();
  const [selectedSpan, setSelectedSpan] = useState<SpanSummary | null>(null);
  const [openSessionId, setOpenSessionId] = useState<string | null>(null);
  const { t } = useTranslation();
  const spanKindLabel = useSpanKindLabel();
  const outcomeLabel = useOutcomeLabel();
  const kindOptions = useMemo(
    () => KIND_FILTER_VALUES.map((value) => ({ value, label: spanKindLabel(value) })),
    [spanKindLabel]
  );

  const columns: ColumnsType<SpanSummary> = [
    {
      title: "ID",
      dataIndex: "id",
      width: 270,
      render: (value: string) => <IdCell value={value} />,
    },
    {
      title: "Type",
      dataIndex: "kind",
      width: 130,
      render: (kind: string) => (
        <Tag color={SPAN_KIND_COLORS[kind] ?? "default"}>{spanKindLabel(kind)}</Tag>
      ),
    },
    {
      title: "Outcome",
      dataIndex: "outcome",
      width: 110,
      render: (value: string | null) =>
        value ? (
          <Tag color={value === "success" ? "green" : "red"}>{outcomeLabel(value)}</Tag>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    { title: "Name", dataIndex: "name", width: 150, ellipsis: true },
    {
      title: "Thread ID",
      dataIndex: "thread_id",
      width: 270,
      render: (value: string | null) =>
        value ? <IdCell value={value} /> : <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Session ID",
      dataIndex: "session_id",
      width: 270,
      render: (value: string) => <IdCell value={value} />,
    },
    {
      title: "Latency",
      dataIndex: "duration_ms",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Model",
      dataIndex: "model_id",
      width: 160,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          {t("admin.spans.title")}
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>

      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder={t("admin.spans.filterByType")}
          style={{ minWidth: 200 }}
          value={filters.kind ?? undefined}
          options={kindOptions}
          onChange={(value) => setKindFilter((value as SpanKindFilter) ?? null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<SpanSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        reorderableColumns
        storageKey="admin-spans-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setSelectedSpan(record),
          style: { cursor: "pointer" },
        })}
      />

      <SpanDrawer
        span={selectedSpan}
        open={selectedSpan !== null}
        onClose={() => setSelectedSpan(null)}
        onOpenSession={(sessionId) => {
          setSelectedSpan(null);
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
