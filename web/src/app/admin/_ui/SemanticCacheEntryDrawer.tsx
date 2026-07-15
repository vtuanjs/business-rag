import { Alert, Descriptions, Drawer, Flex, Spin, Typography } from "antd";
import { useNavigate } from "react-router-dom";
import { useSemanticCacheEntryDetail } from "../_logic/useSemanticCache";

// Read-only detail view for one semantic-cache entry — opened from a row
// click in SemanticCacheTab, mirroring PromptDetailDrawer's list-drives-drawer
// pattern.
export default function SemanticCacheEntryDrawer({
  entryId,
  onClose,
}: {
  entryId: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useSemanticCacheEntryDetail(entryId);
  const navigate = useNavigate();

  return (
    <Drawer
      open={entryId !== null}
      onClose={onClose}
      width={720}
      title="Semantic cache entry"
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
            <Descriptions.Item label="Namespace">{detail.namespace}</Descriptions.Item>
            <Descriptions.Item label="Question">
              {detail.question || <Typography.Text type="secondary">—</Typography.Text>}
            </Descriptions.Item>
            <Descriptions.Item label="Source ref">
              {detail.source_ref ? (
                <Typography.Link
                  onClick={() => {
                    onClose();
                    navigate(`/admin/escalations/${detail.source_ref}`);
                  }}
                >
                  {detail.source_ref}
                </Typography.Link>
              ) : (
                <Typography.Text type="secondary">—</Typography.Text>
              )}
            </Descriptions.Item>
            <Descriptions.Item label="Created">
              {new Date(detail.created_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>
          <Typography.Paragraph
            copyable={{ text: JSON.stringify(detail.payload, null, 2) }}
            style={{
              whiteSpace: "pre-wrap",
              fontFamily: "monospace",
              fontSize: 13,
              background: "rgba(127, 127, 127, 0.08)",
              padding: 12,
              borderRadius: 6,
            }}
          >
            {JSON.stringify(detail.payload, null, 2)}
          </Typography.Paragraph>
        </Flex>
      )}
    </Drawer>
  );
}
