import { Alert, Descriptions, Drawer, Flex, List, Spin, Typography } from "antd";
import { useToolDomainDetail } from "../_logic/useToolDomains";

// Read-only detail view for one catalogued tool domain — opened from a row
// click in ToolDomainsTab (list-drives-drawer pattern, mirroring
// PromptDetailDrawer). Joins in the domain's stored exemplars
// (`ai_tool_domain_exemplars`). These are shown for reference only: routing no
// longer ranks domains by embedding — RouterModule confirms one out of every
// enabled domain — so they are vestigial pending their removal (ADR 0002's
// 2026-07-19 update).
export default function ToolDomainDetailDrawer({
  domainId,
  onClose,
}: {
  domainId: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useToolDomainDetail(domainId);

  return (
    <Drawer
      open={domainId !== null}
      onClose={onClose}
      width={720}
      title={domainId ? `Tool domain — ${domainId}` : "Tool domain"}
    >
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label="Description">{detail.description}</Descriptions.Item>
            <Descriptions.Item label="Catalog hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.catalog_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last updated">
              {new Date(detail.updated_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>

          <div>
            <Typography.Title level={5}>Exemplars ({detail.exemplars.length})</Typography.Title>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              Example queries Layer 1a of the router ranks this domain against.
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
