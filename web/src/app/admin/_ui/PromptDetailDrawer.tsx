import { Alert, Collapse, Descriptions, Drawer, Empty, Flex, Spin, Tag, Typography } from "antd";
import { usePromptDetail, usePromptVersions } from "../_logic/usePrompts";

const promptTextStyle = {
  whiteSpace: "pre-wrap" as const,
  fontFamily: "monospace",
  fontSize: 13,
  background: "rgba(127, 127, 127, 0.08)",
  padding: 12,
  borderRadius: 6,
};

// Read-only detail view for one synced prompt — opened from a row click in
// PromptsTab (list-drives-drawer pattern, mirroring EvalCaseDrawer). Prompt
// text is never editable here: data/prompts/*.yaml is the runtime source of
// truth (ADR 0009), this is a browsable mirror. History is a separate
// browsable mirror too: each row is a `SyncedPromptVersion` snapshot taken
// just before a content-changing `just sync-prompts` overwrote it.
export default function PromptDetailDrawer({
  name,
  onClose,
}: {
  name: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = usePromptDetail(name);
  const { versions, loading: versionsLoading, error: versionsError } = usePromptVersions(name);

  return (
    <Drawer open={name !== null} onClose={onClose} width={720} title={name ? `Prompt — ${name}` : "Prompt"}>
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
            <Descriptions.Item label="Content hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.content_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last synced">
              {new Date(detail.synced_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>
          <Typography.Paragraph copyable={{ text: detail.prompt }} style={promptTextStyle}>
            {detail.prompt}
          </Typography.Paragraph>

          <Typography.Title level={5} style={{ margin: 0 }}>
            Version history
          </Typography.Title>
          {versionsError && <Alert type="error" message={versionsError} showIcon />}
          {versionsLoading && (
            <Flex align="center" justify="center" style={{ minHeight: 80 }}>
              <Spin />
            </Flex>
          )}
          {!versionsLoading && !versionsError && versions.length === 0 && (
            <Empty description="No prior versions — this is the only text this prompt has had" />
          )}
          {versions.length > 0 && (
            <Collapse
              items={versions.map((version, index) => ({
                key: version.id,
                label: (
                  <Flex gap={8} align="center">
                    <Tag>{`v${versions.length - index}`}</Tag>
                    <Typography.Text type="secondary">
                      Replaced {new Date(version.archived_at).toLocaleString()}
                    </Typography.Text>
                  </Flex>
                ),
                children: (
                  <Flex vertical gap={8}>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      Synced {new Date(version.synced_at).toLocaleString()} · hash{" "}
                      <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                        {version.content_hash}
                      </Typography.Text>
                    </Typography.Text>
                    <Typography.Paragraph copyable={{ text: version.prompt }} style={promptTextStyle}>
                      {version.prompt}
                    </Typography.Paragraph>
                  </Flex>
                ),
              }))}
            />
          )}
        </Flex>
      )}
    </Drawer>
  );
}
