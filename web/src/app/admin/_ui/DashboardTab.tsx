import type { CSSProperties } from "react";
import { Alert, Card, Col, Flex, Progress, Row, Segmented, Statistic, Typography } from "antd";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import BaseTable from "../../../components/common/BaseTable";
import RefreshControl from "../../../components/common/RefreshControl";
import { useDashboardStats } from "../_logic/useDashboardStats";
import type { DailyStatPoint, DashboardModelStat, DashboardRange } from "../../../lib/types";

// Fixed hue order, never cycled: threads/input always the primary blue,
// sessions/output always the secondary amber — matches this app's
// ConfigProvider primary (main.tsx) plus one companion accent.
const COLOR_PRIMARY = "#5b8def";
const COLOR_SECONDARY = "#f2b84b";
const COLOR_COST = "#36cfc9";
const COLOR_SUCCESS = "#73d13d";
const COLOR_ERROR = "#ff7875";

// recharts' Tooltip/hover-cursor default to a light/white fill — invisible
// against this app's fixed dark theme (main.tsx's darkAlgorithm) — so every
// chart below overrides both to match the surrounding Card surface.
const TOOLTIP_CONTENT_STYLE: CSSProperties = {
  background: "#1f1f1f",
  border: "1px solid #303030",
  borderRadius: 8,
};
const TOOLTIP_LABEL_STYLE: CSSProperties = { color: "rgba(255, 255, 255, 0.85)" };
const TOOLTIP_CURSOR_FILL = "rgba(255, 255, 255, 0.06)";

const RANGE_OPTIONS: { label: string; value: DashboardRange }[] = [
  { label: "1 day", value: "1d" },
  { label: "7 days", value: "7d" },
  { label: "30 days", value: "30d" },
];

function formatDate(date: string): string {
  // "20260711" -> "Jul 11"
  const year = Number(date.slice(0, 4));
  const month = Number(date.slice(4, 6)) - 1;
  const day = Number(date.slice(6, 8));
  return new Date(Date.UTC(year, month, day)).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function formatTokens(value: number): string {
  return value.toLocaleString();
}

function formatCost(value: number): string {
  return `$${value.toFixed(4)}`;
}

function ChartCard({
  title,
  days,
  series,
  formatter,
}: {
  title: string;
  days: DailyStatPoint[];
  series: { key: keyof DailyStatPoint; label: string; color: string }[];
  formatter: (value: number) => string;
}) {
  const chartData = days.map((d) => ({ ...d, label: formatDate(d.date) }));
  return (
    <Card size="small" title={title} style={{ height: "100%" }}>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={chartData} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.15} vertical={false} />
          <XAxis dataKey="label" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} tickFormatter={formatter} width={70} />
          <Tooltip
            formatter={(value) => formatter(Number(value))}
            contentStyle={TOOLTIP_CONTENT_STYLE}
            labelStyle={TOOLTIP_LABEL_STYLE}
            cursor={{ fill: TOOLTIP_CURSOR_FILL }}
          />
          {series.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
          {series.map((s) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={[4, 4, 0, 0]} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </Card>
  );
}

function ModelBreakdownTable({ models }: { models: DashboardModelStat[] }) {
  const maxCost = Math.max(1e-9, ...models.map((m) => m.cost_usd));

  const columns = [
    { title: "Model", dataIndex: "model", width: 220, ellipsis: true },
    { title: "Provider", dataIndex: "provider", width: 130, render: (v: string | null) => v ?? "—" },
    {
      title: "Input tokens",
      dataIndex: "input_tokens",
      width: 130,
      render: (v: number) => formatTokens(v),
    },
    {
      title: "Output tokens",
      dataIndex: "output_tokens",
      width: 130,
      render: (v: number) => formatTokens(v),
    },
    {
      title: "Success calls",
      dataIndex: "success_calls",
      width: 120,
      render: (v: number) => <span style={{ color: COLOR_SUCCESS }}>{formatTokens(v)}</span>,
    },
    {
      title: "Error calls",
      dataIndex: "error_calls",
      width: 120,
      render: (v: number) => (
        <span style={{ color: v > 0 ? COLOR_ERROR : undefined }}>{formatTokens(v)}</span>
      ),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: 220,
      render: (v: number) => (
        <Flex align="center" gap={8}>
          <span style={{ minWidth: 70 }}>{formatCost(v)}</span>
          <Progress
            percent={(v / maxCost) * 100}
            showInfo={false}
            size="small"
            strokeColor={COLOR_COST}
            style={{ flex: 1 }}
          />
        </Flex>
      ),
    },
  ];

  return (
    <BaseTable<DashboardModelStat>
      rowKey="id"
      columns={columns}
      dataSource={models}
      pageSize={10}
      reorderableColumns
      storageKey="admin-dashboard-model-stats-columns"
    />
  );
}

export default function DashboardTab() {
  const { range, setRange, data, loading, error, reload } = useDashboardStats();

  return (
    <>
      <Flex align="center" justify="space-between" style={{ marginBottom: 16 }}>
        <Typography.Title level={3} style={{ margin: 0 }}>
          Dashboard
        </Typography.Title>
        <Flex gap={12} align="center">
          <Segmented options={RANGE_OPTIONS} value={range} onChange={(v) => setRange(v as DashboardRange)} />
          <RefreshControl onRefresh={reload} loading={loading} />
        </Flex>
      </Flex>

      {error && <Alert type="error" message={error} showIcon style={{ marginBottom: 16 }} />}

      {data && (
        <Flex vertical gap={16}>
          <Row gutter={16}>
            <Col span={6}>
              <Card size="small">
                <Statistic title="Threads created" value={data.totals.total_threads_created} />
              </Card>
            </Col>
            <Col span={6}>
              <Card size="small">
                <Statistic title="Sessions created" value={data.totals.total_sessions_created} />
              </Card>
            </Col>
            <Col span={6}>
              <Card size="small">
                <Statistic
                  title="Total tokens"
                  value={data.totals.total_input_tokens + data.totals.total_output_tokens}
                  formatter={(v) => formatTokens(Number(v))}
                />
              </Card>
            </Col>
            <Col span={6}>
              <Card size="small">
                <Statistic
                  title="Total cost"
                  value={data.totals.total_cost_usd}
                  formatter={(v) => formatCost(Number(v))}
                />
              </Card>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={8}>
              <ChartCard
                title="Threads & sessions"
                days={data.days}
                series={[
                  { key: "total_threads_created", label: "Threads", color: COLOR_PRIMARY },
                  { key: "total_sessions_created", label: "Sessions", color: COLOR_SECONDARY },
                ]}
                formatter={(v) => v.toLocaleString()}
              />
            </Col>
            <Col span={8}>
              <ChartCard
                title="Tokens"
                days={data.days}
                series={[
                  { key: "total_input_tokens", label: "Input", color: COLOR_PRIMARY },
                  { key: "total_output_tokens", label: "Output", color: COLOR_SECONDARY },
                ]}
                formatter={formatTokens}
              />
            </Col>
            <Col span={8}>
              <ChartCard
                title="Cost"
                days={data.days}
                series={[{ key: "total_cost_usd", label: "Cost", color: COLOR_COST }]}
                formatter={formatCost}
              />
            </Col>
          </Row>

          <Card size="small" title="Tokens & cost by provider/model">
            <ModelBreakdownTable models={data.models} />
          </Card>
        </Flex>
      )}
    </>
  );
}
