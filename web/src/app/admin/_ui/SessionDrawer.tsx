import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { DownOutlined, UpOutlined } from "@ant-design/icons";
import { Alert, Button, Descriptions, Drawer, Flex, Spin, Table, Tag, Tooltip, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import type { ScoreSummary, SpanSummary } from "../../../lib/types";
import { useSessionDetail } from "../_logic/useSessionDetail";
import { splitSpanAttributes } from "../_logic/spanAttributes";
import { useOutcomeLabel, useSpanKindLabel, SPAN_KIND_COLORS } from "../_logic/spanLabels";
import RefreshControl from "../../../components/common/RefreshControl";

const MIN_DRAWER_WIDTH = 520;
const DEFAULT_DRAWER_WIDTH = 800;
const MIN_COLUMN_WIDTH = 60;
const HIGHLIGHT_MS = 2_000;

const DRAWER_WIDTH_STORAGE_KEY = "admin-session-drawer-width";
const COL_WIDTHS_STORAGE_KEY = "admin-session-drawer-col-widths";
const DEFAULT_COL_WIDTHS = {
  kind: 130,
  name: 220,
  model: 180,
  outcome: 110,
  duration: 90,
  cost: 90,
};

function loadStoredNumber(key: string, fallback: number): number {
  const raw = localStorage.getItem(key);
  const parsed = raw == null ? NaN : Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function loadStoredColWidths(): typeof DEFAULT_COL_WIDTHS {
  try {
    const raw = localStorage.getItem(COL_WIDTHS_STORAGE_KEY);
    if (!raw) return DEFAULT_COL_WIDTHS;
    const parsed = JSON.parse(raw);
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      Object.keys(DEFAULT_COL_WIDTHS).every((key) => typeof parsed[key] === "number")
    ) {
      return { ...DEFAULT_COL_WIDTHS, ...parsed };
    }
  } catch {
    // fall through to defaults
  }
  return DEFAULT_COL_WIDTHS;
}

// Drag handle on a Drawer's left edge — antd's Drawer has no built-in resize,
// so width is plain component state nudged by a `mousedown`→`mousemove`
// drag, same "no new dependency" approach `ResizableHeaderCell` below uses
// for column widths.
function DrawerResizeHandle({
  width,
  onResize,
}: {
  width: number;
  onResize: (width: number) => void;
}) {
  return (
    <div
      onMouseDown={(e) => {
        e.preventDefault();
        const startX = e.clientX;
        const startWidth = width;
        function onMove(ev: MouseEvent) {
          const next = Math.min(
            Math.max(startWidth + (startX - ev.clientX), MIN_DRAWER_WIDTH),
            window.innerWidth - 40
          );
          onResize(next);
        }
        function onUp() {
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
        }
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      }}
      style={{
        position: "fixed",
        top: 0,
        bottom: 0,
        left: `calc(100vw - ${width}px - 3px)`,
        width: 6,
        cursor: "col-resize",
        zIndex: 1001,
      }}
    />
  );
}

// Draggable-right-edge `<th>` used via `Table`'s `components.header.cell` —
// the standard workaround for antd `Table` having no built-in resizable
// columns, without pulling in `react-resizable` for one table.
function ResizableHeaderCell(
  props: React.HTMLAttributes<HTMLTableCellElement> & {
    width?: number;
    onResize?: (width: number) => void;
  }
) {
  const { width, onResize, style, children, ...restProps } = props;
  if (!width || !onResize) {
    return (
      <th style={style} {...restProps}>
        {children}
      </th>
    );
  }
  const handleResize = onResize;
  return (
    <th style={{ ...style, position: "relative" }} {...restProps}>
      {children}
      <span
        onMouseDown={(e) => {
          e.stopPropagation();
          e.preventDefault();
          const startX = e.clientX;
          const startWidth = width;
          function onMove(ev: MouseEvent) {
            handleResize(Math.max(startWidth + (ev.clientX - startX), MIN_COLUMN_WIDTH));
          }
          function onUp() {
            window.removeEventListener("mousemove", onMove);
            window.removeEventListener("mouseup", onUp);
          }
          window.addEventListener("mousemove", onMove);
          window.addEventListener("mouseup", onUp);
        }}
        style={{
          position: "absolute",
          right: -4,
          top: 0,
          bottom: 0,
          width: 8,
          cursor: "col-resize",
          zIndex: 1,
          touchAction: "none",
        }}
      />
    </th>
  );
}

// Truncated cell text with the full value available on hover — plain
// `ellipsis: true` columns only get a native `title` tooltip when the cell
// renders raw text; every column here uses a custom `render`, which
// suppresses that, so long values (model ids, span names) were unreadable
// once the column narrowed. Wrapping in `Tooltip` restores "hover to read
// the rest" regardless of column width.
function EllipsisCell({ text }: { text: string }) {
  return (
    <Tooltip title={text} placement="topLeft">
      <span
        style={{ display: "block", overflow: "hidden", textOverflow: "ellipsis" }}
      >
        {text}
      </span>
    </Tooltip>
  );
}

interface SpanNode extends SpanSummary {
  depth: number;
}

// Reconstructs the parent/child span tree within one session and flattens it
// to preorder (root, then each subtree) so it can render as an indented
// table — matching Langfuse's trace waterfall. `id`/`parent_id` are both
// OTel's own span-id space (see `TraceSpan`'s docstring), so a child's
// `parent_id` matches directly against another row's `id`.
function flattenTree(spans: SpanSummary[]): SpanNode[] {
  const byId = new Map<string, SpanSummary>();
  for (const span of spans) {
    byId.set(span.id, span);
  }
  const childrenOf = new Map<string, SpanSummary[]>();
  const roots: SpanSummary[] = [];
  for (const span of spans) {
    const parent = span.parent_id ? byId.get(span.parent_id) : undefined;
    if (parent) {
      const bucket = childrenOf.get(parent.id) ?? [];
      bucket.push(span);
      childrenOf.set(parent.id, bucket);
    } else {
      roots.push(span);
    }
  }
  const byStart = (a: SpanSummary, b: SpanSummary) =>
    new Date(a.started_at).getTime() - new Date(b.started_at).getTime();

  const out: SpanNode[] = [];
  function visit(span: SpanSummary, depth: number) {
    out.push({ ...span, depth });
    const children = (childrenOf.get(span.id) ?? []).sort(byStart);
    for (const child of children) visit(child, depth + 1);
  }
  roots.sort(byStart).forEach((root) => visit(root, 0));
  return out;
}

// Side-panel "peek" for one full session (a `TraceSession`'s span/score
// waterfall) — opened from the Sessions detail page (per-session) or from
// SpanDrawer's "Open full session" link, without ever leaving the page it was
// opened from.
export default function SessionDrawer({
  sessionId,
  open,
  onClose,
}: {
  sessionId: string | null;
  open: boolean;
  onClose: () => void;
}) {
  const { detail, loading, error, reload } = useSessionDetail(sessionId, open);
  const nodes = detail ? flattenTree(detail.spans) : [];
  const navigate = useNavigate();
  const spanKindLabel = useSpanKindLabel();
  const outcomeLabel = useOutcomeLabel();

  const openThread = (threadId: string) => {
    onClose();
    navigate(`/admin/thread/${threadId}`);
  };

  const [drawerWidth, setDrawerWidth] = useState(() =>
    loadStoredNumber(DRAWER_WIDTH_STORAGE_KEY, DEFAULT_DRAWER_WIDTH)
  );
  const [colWidths, setColWidths] = useState(loadStoredColWidths);
  const resizeCol = (key: keyof typeof colWidths) => (width: number) =>
    setColWidths((prev) => ({ ...prev, [key]: width }));

  useEffect(() => {
    localStorage.setItem(DRAWER_WIDTH_STORAGE_KEY, String(drawerWidth));
  }, [drawerWidth]);

  useEffect(() => {
    localStorage.setItem(COL_WIDTHS_STORAGE_KEY, JSON.stringify(colWidths));
  }, [colWidths]);

  // Controlled (rather than antd's default uncontrolled) expand state so
  // `expandedRowRender` can offer its own "Collapse" control at the bottom
  // of a long span's content — otherwise collapsing means scrolling back up
  // to the row's `+`/`-` icon, which can be off-screen for a long input/
  // output/metadata dump.
  const [expandedKeys, setExpandedKeys] = useState<string[]>([]);

  // A row's position shifts the moment it collapses (every row below it
  // jumps up to fill the space), so the highlight can't only apply while
  // `expandedKeys` contains it — the eye loses the row exactly when the
  // layout moves. `highlightedId` instead marks whichever row was just
  // expanded *or* collapsed and holds the highlight for `HIGHLIGHT_MS`
  // after the fact, so the row that just moved is still easy to find.
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const highlightTimeout = useRef<ReturnType<typeof setTimeout> | null>(null);
  const markHighlight = (id: string) => {
    setHighlightedId(id);
    if (highlightTimeout.current) clearTimeout(highlightTimeout.current);
    highlightTimeout.current = setTimeout(() => setHighlightedId(null), HIGHLIGHT_MS);
  };

  const collapseSpan = (id: string) => {
    setExpandedKeys((prev) => prev.filter((key) => key !== id));
    markHighlight(id);
  };

  const spanColumns: ColumnsType<SpanNode> = [
    {
      title: "",
      key: "index",
      width: 44,
      render: (_: unknown, __: SpanNode, index: number) => (
        <Typography.Text type="secondary" style={{ whiteSpace: "nowrap" }}>
          {index + 1}
        </Typography.Text>
      ),
    },
    {
      title: "Kind",
      dataIndex: "kind",
      width: colWidths.kind,
      onHeaderCell: () => ({ width: colWidths.kind, onResize: resizeCol("kind") }),
      render: (kind: string) => (
        <Tag color={SPAN_KIND_COLORS[kind] ?? "default"}>{spanKindLabel(kind)}</Tag>
      ),
    },
    {
      title: "Name",
      dataIndex: "name",
      width: colWidths.name,
      onHeaderCell: () => ({ width: colWidths.name, onResize: resizeCol("name") }),
      render: (name: string, span: SpanNode) => (
        <div style={{ paddingLeft: span.depth * 20 }}>
          <EllipsisCell text={`${span.depth > 0 ? "↳ " : ""}${name}`} />
        </div>
      ),
    },
    {
      title: "Model",
      dataIndex: "model_id",
      width: colWidths.model,
      onHeaderCell: () => ({ width: colWidths.model, onResize: resizeCol("model") }),
      render: (value: string | null) =>
        value ? <EllipsisCell text={value} /> : <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Outcome",
      dataIndex: "outcome",
      width: colWidths.outcome,
      onHeaderCell: () => ({ width: colWidths.outcome, onResize: resizeCol("outcome") }),
      render: (value: string | null) =>
        value ? (
          <Tag color={value === "success" ? "green" : "red"}>{outcomeLabel(value)}</Tag>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Duration",
      dataIndex: "duration_ms",
      width: colWidths.duration,
      onHeaderCell: () => ({ width: colWidths.duration, onResize: resizeCol("duration") }),
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: colWidths.cost,
      onHeaderCell: () => ({ width: colWidths.cost, onResize: resizeCol("cost") }),
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
  ];
  const spanTableWidth = 44 + Object.values(colWidths).reduce((a, b) => a + b, 0);

  // antd gives each `<td>` its own opaque background, which paints over
  // whatever color is set on the parent `<tr>` (via `onRow`) — so the
  // highlight has to be applied per-cell (`onCell`) instead, or it's
  // invisible outside the thin gaps between cells.
  const isRowHighlighted = (span: SpanNode) =>
    expandedKeys.includes(span.id) || highlightedId === span.id;
  const highlightedCell = (span: SpanNode) =>
    isRowHighlighted(span)
      ? { style: { backgroundColor: "rgba(22, 119, 255, 0.35)" } }
      : {};
  const spanColumnsHighlighted = spanColumns.map((col) => ({
    ...col,
    onCell: highlightedCell,
  }));

  const scoreColumns: ColumnsType<ScoreSummary> = [
    { title: "Name", dataIndex: "name", width: 180 },
    { title: "Type", dataIndex: "data_type", width: 110 },
    {
      title: "Value",
      key: "value",
      render: (_: unknown, score: ScoreSummary) => score.value_num ?? score.value_str ?? "—",
    },
  ];

  return (
    <Drawer
      title="Session"
      open={open}
      onClose={onClose}
      width={drawerWidth}
      extra={<RefreshControl onRefresh={reload} loading={loading} disabled={!open} />}
    >
      {open && <DrawerResizeHandle width={drawerWidth} onResize={setDrawerWidth} />}
      {loading && !detail && (
        <Flex align="center" justify="center" style={{ minHeight: 300 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && (
        <Flex vertical gap={16}>
          <Descriptions bordered column={2} size="small">
            <Descriptions.Item label="Kind">{spanKindLabel(detail.kind)}</Descriptions.Item>
            <Descriptions.Item label="Started">
              {new Date(detail.started_at).toLocaleString()}
            </Descriptions.Item>
            <Descriptions.Item label="Ended">
              {detail.ended_at ? new Date(detail.ended_at).toLocaleString() : "—"}
            </Descriptions.Item>
            <Descriptions.Item label="Session ID">
              <Typography.Text copyable={{ text: detail.id }}>{detail.id}</Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Thread">
              {detail.thread_id ? (
                <Button type="link" style={{ padding: 0, height: "auto" }} onClick={() => openThread(detail.thread_id as string)}>
                  {detail.thread_id}
                </Button>
              ) : (
                "—"
              )}
            </Descriptions.Item>
            <Descriptions.Item label="User">{detail.user_id ?? "—"}</Descriptions.Item>
            <Descriptions.Item label="Request">{detail.request_id || "—"}</Descriptions.Item>
            <Descriptions.Item label="Eval run">
              {detail.eval_run_id ? (
                <Typography.Text copyable={{ text: detail.eval_run_id }}>
                  {detail.eval_run_id}
                </Typography.Text>
              ) : (
                "—"
              )}
            </Descriptions.Item>
            <Descriptions.Item label="Spans">{detail.span_count}</Descriptions.Item>
            <Descriptions.Item label="Cost">
              {detail.total_cost_usd == null ? "—" : `$${detail.total_cost_usd.toFixed(4)}`}
            </Descriptions.Item>
            <Descriptions.Item label="Tokens">{detail.total_tokens ?? "—"}</Descriptions.Item>
          </Descriptions>

          <Typography.Title level={5} style={{ margin: 0 }}>
            Spans ({nodes.length})
          </Typography.Title>
          <Table<SpanNode>
            rowKey="id"
            size="small"
            columns={spanColumnsHighlighted}
            dataSource={nodes}
            pagination={false}
            scroll={{ x: spanTableWidth }}
            components={{ header: { cell: ResizableHeaderCell } }}
            expandable={{
              rowExpandable: (span) => Object.keys(span.attributes).length > 0,
              expandIcon: ({ expanded, onExpand, record, expandable }) =>
                expandable ? (
                  <Button
                    type="text"
                    size="small"
                    icon={expanded ? <UpOutlined /> : <DownOutlined />}
                    onClick={(e) => onExpand(record, e)}
                  />
                ) : null,
              expandedRowKeys: expandedKeys,
              onExpandedRowsChange: (keys) => {
                const nextKeys = keys as string[];
                const toggledId =
                  nextKeys.find((key) => !expandedKeys.includes(key)) ??
                  expandedKeys.find((key) => !nextKeys.includes(key));
                setExpandedKeys(nextKeys);
                if (toggledId) markHighlight(toggledId);
              },
              expandedRowRender: (span) => {
                const { input, output, metadata, rest } = splitSpanAttributes(span.attributes);
                return (
                  <Flex vertical gap={8}>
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
                    <Flex justify="flex-start">
                      <Button
                        size="small"
                        icon={<UpOutlined />}
                        onClick={() => collapseSpan(span.id)}
                      >
                        Collapse
                      </Button>
                    </Flex>
                  </Flex>
                );
              },
            }}
          />

          <Typography.Title level={5} style={{ margin: 0 }}>
            Scores ({detail.scores.length})
          </Typography.Title>
          <Table<ScoreSummary>
            rowKey="id"
            size="small"
            columns={scoreColumns}
            dataSource={detail.scores}
            pagination={false}
          />
        </Flex>
      )}
    </Drawer>
  );
}
