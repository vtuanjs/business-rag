import { Alert, Descriptions, Drawer, Flex, List, Spin, Tag, Typography } from "antd";
import { useToolDetail } from "../_logic/useTools";

// Read-only detail view for one catalogued tool — opened from a row click in
// ToolsTab (list-drives-drawer pattern, mirroring PromptDetailDrawer). Joins
// in the tool's Layer-2 retrieval exemplars (`ai_tool_exemplars`), what
// Layer 2 of the router ranks against — see ADR 0002.
export default function ToolDetailDrawer({
  name,
  onClose,
}: {
  name: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useToolDetail(name);

  return (
    <Drawer open={name !== null} onClose={onClose} width={720} title={name ? `Tool — ${name}` : "Tool"}>
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label="Domain">
              <Tag>{detail.domain_id}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="Description">{detail.description}</Descriptions.Item>
            <Descriptions.Item label="Content hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.content_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last updated">
              {new Date(detail.updated_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>

          <div>
            <Typography.Title level={5}>Schema</Typography.Title>
            <Typography.Paragraph
              copyable={{ text: JSON.stringify(detail.tool_schema, null, 2) }}
              style={{
                whiteSpace: "pre-wrap",
                fontFamily: "monospace",
                fontSize: 12,
                background: "rgba(127, 127, 127, 0.08)",
                padding: 12,
                borderRadius: 6,
              }}
            >
              {JSON.stringify(detail.tool_schema, null, 2)}
            </Typography.Paragraph>
          </div>

          <div>
            <Typography.Title level={5}>Exemplars ({detail.exemplars.length})</Typography.Title>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              Example queries Layer 2 of the router ranks this tool against.
            </Typography.Text>
            <List
              size="small"
              bordered
              dataSource={detail.exemplars}
              renderItem={(exemplar) => <List.Item>{exemplar.exemplar_text}</List.Item>}
              style={{ marginTop: 8 }}
            />
          </div>
        </Flex>
      )}
    </Drawer>
  );
}
