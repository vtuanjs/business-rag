import { useState } from "react";
import { DeleteOutlined, UploadOutlined } from "@ant-design/icons";
import {
  Alert,
  Button,
  Drawer,
  Empty,
  Flex,
  Popconfirm,
  Spin,
  Table,
  Tag,
  Typography,
  Upload,
  message,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import type { UploadFile } from "antd/es/upload/interface";
import { useDocumentFiles } from "../_logic/useDocumentFiles";
import type { DocumentFileResponse, DocumentResponse } from "../../../lib/types";

const ACCEPTED_EXTENSIONS = ".pdf,.docx,.pptx,.html,.htm,.md,.txt";

const STATUS_COLORS: Record<string, string> = {
  PENDING: "gold",
  PROCESSING: "blue",
  READY: "green",
  FAILED: "red",
};

// Click-a-document → this drawer, to view/add/remove that document's files
// (sub-documents). List-drives-drawer pattern (mirrors PromptDetailDrawer):
// the parent DocumentsTab holds the open document in state and passes it in.
export default function DocumentFilesDrawer({
  document,
  onClose,
}: {
  document: DocumentResponse | null;
  onClose: () => void;
}) {
  const { files, loading, busy, error, addFiles, removeFile, renameFile } = useDocumentFiles(
    document?.id ?? null,
  );
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);

  async function handleAdd() {
    const toUpload = fileList
      .map((item) => item.originFileObj)
      .filter((f): f is NonNullable<typeof f> => Boolean(f)) as File[];
    if (toUpload.length === 0) {
      message.error("Choose one or more files to add");
      return;
    }
    const ok = await addFiles(toUpload);
    if (ok) {
      message.success(`Added ${toUpload.length} file(s) for ingestion`);
      setFileList([]);
    }
  }

  async function handleRemove(file: DocumentFileResponse) {
    setRemovingId(file.id);
    try {
      await removeFile(file.id);
      message.success(`Removed "${file.filename || file.source_uri}"`);
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setRemovingId(null);
    }
  }

  // The editable value defaults to the raw file name (the .md upload key)
  // when a file has no title of its own yet.
  async function handleRename(file: DocumentFileResponse, next: string) {
    const trimmed = next.trim();
    if (!trimmed || trimmed === file.title) return;
    setRenamingId(file.id);
    try {
      await renameFile(file.id, trimmed);
      message.success("Renamed file");
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setRenamingId(null);
    }
  }

  const columns: ColumnsType<DocumentFileResponse> = [
    {
      title: "Title",
      dataIndex: "title",
      render: (value: string | null, file) => (
        <Typography.Text
          editable={{
            onChange: (next) => handleRename(file, next),
            triggerType: renamingId === file.id ? [] : ["text", "icon"],
          }}
        >
          {value || file.filename || file.source_uri}
        </Typography.Text>
      ),
    },
    {
      title: "File",
      dataIndex: "filename",
      render: (value: string | null, file) => value || file.source_uri,
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 120,
      render: (value: string) => <Tag color={STATUS_COLORS[value] || "default"}>{value}</Tag>,
    },
    {
      title: "Pages",
      dataIndex: "page_count",
      width: 80,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "",
      key: "actions",
      width: 60,
      render: (_, file) => (
        <Popconfirm
          title="Remove this file?"
          description="This deletes the file and everything derived from it (chunks, figures) permanently."
          okText="Remove"
          okButtonProps={{ danger: true }}
          onConfirm={() => handleRemove(file)}
        >
          <Button type="text" danger icon={<DeleteOutlined />} loading={removingId === file.id} />
        </Popconfirm>
      ),
    },
  ];

  return (
    <Drawer
      open={document !== null}
      onClose={onClose}
      width={720}
      title={document ? `Files — ${document.title || "Document"}` : "Files"}
    >
      <Flex vertical gap={16}>
        <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
          A document can hold multiple files (sub-documents). Add or remove files here; each is
          parsed, chunked and embedded independently.
        </Typography.Paragraph>
        {error && <Alert type="error" message={error} showIcon />}

        <Flex gap={8} align="start" wrap="wrap">
          <Upload
            fileList={fileList}
            beforeUpload={() => false}
            onChange={({ fileList: next }) => setFileList(next)}
            multiple
            accept={ACCEPTED_EXTENSIONS}
          >
            <Button icon={<UploadOutlined />}>Select files</Button>
          </Upload>
          <Button
            type="primary"
            onClick={handleAdd}
            loading={busy}
            disabled={fileList.length === 0}
          >
            Add &amp; ingest
          </Button>
        </Flex>

        {loading ? (
          <Flex align="center" justify="center" style={{ minHeight: 120 }}>
            <Spin size="large" />
          </Flex>
        ) : (
          <Table<DocumentFileResponse>
            rowKey="id"
            columns={columns}
            dataSource={files}
            pagination={false}
            locale={{ emptyText: <Empty description="No files yet" /> }}
          />
        )}
      </Flex>
    </Drawer>
  );
}
