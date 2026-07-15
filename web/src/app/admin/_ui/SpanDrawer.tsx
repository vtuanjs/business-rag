import { Descriptions, Drawer, Flex, Tag, Typography } from "antd";
import type { SpanSummary } from "../../../lib/types";
import { splitSpanAttributes } from "../_logic/spanAttributes";
import { useOutcomeLabel, useSpanKindLabel, SPAN_KIND_COLORS } from "../_logic/spanLabels";

// Side-panel "peek" for one observation — Langfuse opens a Drawer from the
// Tracing table rather than navigating away; this mirrors that. "Open full
// session" hands off to SessionDrawer (also a Drawer, no page nav) via
// `onOpenSession`.
export default function SpanDrawer({
  span,
  open,
  onClose,
  onOpenSession,
}: {
  span: SpanSummary | null;
  open: boolean;
  onClose: () => void;
  onOpenSession: (sessionId: string) => void;
}) {
  const spanKindLabel = useSpanKindLabel();
  const outcomeLabel = useOutcomeLabel();

  if (!span) return null;

  const { input, output, metadata, rest } = splitSpanAttributes(span.attributes);

  return (
    <Drawer
      title={
        <Flex align="center" gap={8}>
          <Tag color={SPAN_KIND_COLORS[span.kind] ?? "default"}>{spanKindLabel(span.kind)}</Tag>
          <Typography.Text strong>{span.name}</Typography.Text>
        </Flex>
      }
      open={open}
      onClose={onClose}
      width={640}
      extra={
        <Typography.Link onClick={() => onOpenSession(span.session_id)}>
          Open full session →
        </Typography.Link>
      }
    >
      <Flex vertical gap={16}>
        <Descriptions bordered column={1} size="small">
          <Descriptions.Item label="Session ID">
            <Typography.Text code>{span.session_id}</Typography.Text>
          </Descriptions.Item>
          <Descriptions.Item label="Thread ID">
            {span.thread_id ? (
              <Typography.Text code>{span.thread_id}</Typography.Text>
            ) : (
              "—"
            )}
          </Descriptions.Item>
          <Descriptions.Item label="ID">
            <Typography.Text code>{span.id}</Typography.Text>
          </Descriptions.Item>
          <Descriptions.Item label="Started">
            {new Date(span.started_at).toLocaleString()}
          </Descriptions.Item>
          <Descriptions.Item label="Model">{span.model_id || "—"}</Descriptions.Item>
          <Descriptions.Item label="Provider">{span.provider || "—"}</Descriptions.Item>
          <Descriptions.Item label="Outcome">
            {span.outcome ? (
              <Tag color={span.outcome === "success" ? "green" : "red"}>
                {outcomeLabel(span.outcome)}
              </Tag>
            ) : (
              "—"
            )}
          </Descriptions.Item>
          <Descriptions.Item label="Latency">
            {span.duration_ms == null ? "—" : `${Math.round(span.duration_ms)}ms`}
          </Descriptions.Item>
          <Descriptions.Item label="Time to first token">
            {span.ttft_ms == null ? "—" : `${Math.round(span.ttft_ms)}ms`}
          </Descriptions.Item>
          <Descriptions.Item label="Cost">
            {span.cost_usd == null ? "—" : `$${span.cost_usd.toFixed(4)}`}
          </Descriptions.Item>
          <Descriptions.Item label="Tokens">
            {span.input_tokens == null && span.output_tokens == null
              ? "—"
              : `${span.input_tokens ?? 0} in / ${span.output_tokens ?? 0} out`}
          </Descriptions.Item>
          {span.error && (
            <Descriptions.Item label="Error">
              <Typography.Text type="danger">{span.error}</Typography.Text>
            </Descriptions.Item>
          )}
        </Descriptions>

        {input !== undefined && (
          <div>
            <Typography.Text type="secondary">Input</Typography.Text>
            <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>{String(input)}</pre>
          </div>
        )}
        {output !== undefined && (
          <div>
            <Typography.Text type="secondary">Output</Typography.Text>
            <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>{String(output)}</pre>
          </div>
        )}
        {Object.keys(metadata).length > 0 && (
          <div>
            <Typography.Text type="secondary">Metadata</Typography.Text>
            <Descriptions
              bordered
              size="small"
              column={1}
              style={{ marginTop: 4 }}
              items={Object.entries(metadata).map(([key, value]) => ({
                key,
                label: key,
                children: value,
              }))}
            />
          </div>
        )}
        {Object.keys(rest).length > 0 && (
          <div>
            <Typography.Text type="secondary">Attributes</Typography.Text>
            <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>
              {JSON.stringify(rest, null, 2)}
            </pre>
          </div>
        )}
      </Flex>
    </Drawer>
  );
}
