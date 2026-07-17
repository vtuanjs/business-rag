import { Alert, Drawer, Empty, Spin, Table, Tag, Tooltip, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { CHUNK_PAGE_SIZE, useDocumentChunks } from "../_logic/useDocumentChunks";
import type { ChunkResponse, DocumentResponse } from "../../../lib/types";

// Click a document → this drawer, to inspect the chunks it actually indexed.
// List-drives-drawer pattern, mirroring DocumentFilesDrawer.
//
// Read-only on purpose (ADR 0019): chunks are derived from their file and are
// deleted/recreated on every re-ingest, so an edit here would be discarded by
// the next sync — and editing the text without re-embedding would desync
// full-text search from vector search silently. Corrections go to the file.
export default function DocumentChunksDrawer({
  document,
  onClose,
}: {
  document: DocumentResponse | null;
  onClose: () => void;
}) {
  const { chunks, total, page, setPage, loading, error } = useDocumentChunks(document?.id ?? null);

  const columns: ColumnsType<ChunkResponse> = [
    {
      title: "#",
      dataIndex: "ordinal",
      width: 60,
    },
    {
      title: "Text",
      dataIndex: "text",
      render: (value: string, chunk) => (
        <div>
          {chunk.context_header ? (
            <Tooltip title="Prepended to the embedded text and full-text index — never shown to the model.">
              <Typography.Text type="secondary" italic style={{ display: "block" }}>
                {chunk.context_header}
              </Typography.Text>
            </Tooltip>
          ) : null}
          <Typography.Paragraph ellipsis={{ rows: 3, expandable: true }} style={{ marginBottom: 0 }}>
            {value}
          </Typography.Paragraph>
        </div>
      ),
    },
    {
      title: "Page",
      dataIndex: "page_no",
      width: 70,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "Section",
      dataIndex: "section_path",
      width: 160,
      render: (value: string | null) => value || "—",
    },
    {
      title: "Embedded",
      dataIndex: "embedding_present",
      width: 110,
      // A missing embedding means the chunk is invisible to vector search —
      // worth spotting, hence its own column rather than a detail field.
      render: (value: boolean) =>
        value ? <Tag color="green">yes</Tag> : <Tag color="red">no</Tag>,
    },
  ];

  return (
    <Drawer
      title={document ? `Chunks — ${document.title || document.id}` : "Chunks"}
      open={document !== null}
      onClose={onClose}
      width={880}
      destroyOnHidden
    >
      {error ? <Alert type="error" message={error} style={{ marginBottom: 16 }} /> : null}
      <Alert
        type="info"
        showIcon
        message="Read-only"
        description="Chunks are rebuilt from their source file on every re-ingest. To correct content, upload a corrected file and supersede the old one."
        style={{ marginBottom: 16 }}
      />
      {loading ? (
        <Spin />
      ) : chunks.length === 0 ? (
        <Empty description="No chunks — this document may not have finished ingesting." />
      ) : (
        <Table
          rowKey="id"
          size="small"
          columns={columns}
          dataSource={chunks}
          pagination={{
            current: page,
            pageSize: CHUNK_PAGE_SIZE,
            total,
            onChange: setPage,
            showSizeChanger: false,
          }}
        />
      )}
    </Drawer>
  );
}
