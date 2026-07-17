import { useState } from "react";
import {
  DeleteOutlined,
  FileSearchOutlined,
  HistoryOutlined,
  UploadOutlined,
} from "@ant-design/icons";
import {
  Alert,
  Button,
  Drawer,
  Empty,
  Flex,
  Form,
  Input,
  Modal,
  Popconfirm,
  Table,
  Tag,
  Typography,
  Upload,
  message,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import type { UploadFile } from "antd/es/upload/interface";
import { useDocumentUpload } from "../_logic/useDocumentUpload";
import { useIngestionTrace } from "../_logic/useIngestionTrace";
import type { DocumentResponse } from "../../../lib/types";
import DocumentChunksDrawer from "./DocumentChunksDrawer";
import DocumentFilesDrawer from "./DocumentFilesDrawer";
import SessionDrawer from "./SessionDrawer";

const ACCEPTED_EXTENSIONS = ".pdf,.docx,.pptx,.html,.htm,.md,.txt";

const STATUS_COLORS: Record<string, string> = {
  PENDING: "gold",
  PROCESSING: "blue",
  READY: "green",
  FAILED: "red",
};

interface UploadFormValues {
  title?: string;
}

// Registers an already-uploaded file for RAG ingestion: `POST /files` (the
// existing generic upload endpoint, now also accepting document content
// types alongside images) then `POST /documents` with the returned path.
// The table lists every document via `GET /documents` and polls while any
// row is still PENDING/PROCESSING — see useDocumentUpload.
export default function DocumentsTab() {
  const { documents, loading, uploading, error, upload, remove, rename } = useDocumentUpload();
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [form] = Form.useForm<UploadFormValues>();
  const [traceDocumentId, setTraceDocumentId] = useState<string | null>(null);
  const [filesDocument, setFilesDocument] = useState<DocumentResponse | null>(null);
  const [chunksDocument, setChunksDocument] = useState<DocumentResponse | null>(null);
  const { trace, loading: traceLoading } = useIngestionTrace(traceDocumentId);

  function closeTrace() {
    setTraceDocumentId(null);
  }

  function openModal() {
    setModalOpen(true);
  }

  function closeModal() {
    setModalOpen(false);
    form.resetFields();
    setFileList([]);
  }

  async function handleUpload(values: UploadFormValues) {
    const files = fileList
      .map((item) => item.originFileObj)
      .filter((f): f is NonNullable<typeof f> => Boolean(f)) as File[];
    if (files.length === 0) {
      message.error("Choose one or more files to upload");
      return;
    }
    const document = await upload(files, values.title?.trim() || null);
    if (document) {
      message.success(`Queued "${document.title || "document"}" (${files.length} file(s))`);
      closeModal();
    }
  }

  async function handleRename(document: DocumentResponse, title: string) {
    const trimmed = title.trim();
    if (!trimmed || trimmed === document.title) return;
    setRenamingId(document.id);
    try {
      await rename(document.id, trimmed);
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setRenamingId(null);
    }
  }

  async function handleDelete(document: DocumentResponse) {
    setDeletingId(document.id);
    try {
      await remove(document.id);
      message.success(`Deleted "${document.title || "document"}"`);
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setDeletingId(null);
    }
  }

  const columns: ColumnsType<DocumentResponse> = [
    {
      title: "Title",
      dataIndex: "title",
      render: (value: string | null, document) => (
        <Typography.Text
          editable={{
            onChange: (next) => handleRename(document, next),
            triggerType: renamingId === document.id ? [] : ["text", "icon"],
          }}
        >
          {value || "Untitled"}
        </Typography.Text>
      ),
    },
    {
      title: "Files",
      dataIndex: "file_count",
      width: 90,
      render: (value: number, document) => (
        <a onClick={() => setFilesDocument(document)}>
          {value} file{value === 1 ? "" : "s"}
        </a>
      ),
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 120,
      render: (value: string) => <Tag color={STATUS_COLORS[value] || "default"}>{value}</Tag>,
    },
    {
      title: "Created",
      dataIndex: "created_at",
      width: 200,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "",
      key: "actions",
      width: 160,
      render: (_, document) => (
        <Flex>
          <Button
            type="text"
            icon={<FileSearchOutlined />}
            title="Inspect chunks"
            onClick={() => setChunksDocument(document)}
          />
          <Button
            type="text"
            icon={<HistoryOutlined />}
            title="View ingestion trace"
            onClick={() => setTraceDocumentId(document.id)}
          />
          <Popconfirm
            title="Delete this document?"
            description="This removes it and everything derived from it (chunks, figures, knowledge graph) permanently."
            okText="Delete"
            okButtonProps={{ danger: true }}
            onConfirm={() => handleDelete(document)}
          >
            <Button
              type="text"
              danger
              icon={<DeleteOutlined />}
              loading={deletingId === document.id}
            />
          </Popconfirm>
        </Flex>
      ),
    },
  ];

  const traceOpen = traceDocumentId !== null;
  const hasSession = trace?.session != null;

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Documents
      </Typography.Title>
      <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
        Upload a document to add it to the shared knowledge base. Ingestion (parse, chunk, embed) runs
        in the background; this list updates automatically until it finishes.
      </Typography.Paragraph>
      {error && <Alert type="error" message={error} showIcon />}

      <Flex>
        <Button type="primary" icon={<UploadOutlined />} onClick={openModal}>
          Upload &amp; ingest
        </Button>
      </Flex>

      <Modal
        title="Upload &amp; ingest document"
        open={modalOpen}
        onCancel={closeModal}
        footer={null}
        destroyOnClose
      >
        <Form<UploadFormValues> form={form} layout="vertical" onFinish={handleUpload}>
          <Form.Item name="title" label="Title">
            <Input placeholder="Title (optional)" />
          </Form.Item>
          <Form.Item required label="Files">
            <Upload
              fileList={fileList}
              beforeUpload={() => false}
              onChange={({ fileList: next }) => setFileList(next)}
              multiple
              accept={ACCEPTED_EXTENSIONS}
            >
              <Button icon={<UploadOutlined />}>Select files</Button>
            </Upload>
          </Form.Item>
          <Form.Item style={{ marginBottom: 0, textAlign: "right" }}>
            <Button type="primary" htmlType="submit" loading={uploading}>
              Process
            </Button>
          </Form.Item>
        </Form>
      </Modal>

      <Table<DocumentResponse>
        rowKey="id"
        columns={columns}
        dataSource={documents}
        loading={loading}
        pagination={false}
        locale={{ emptyText: "No documents uploaded yet" }}
      />

      <DocumentFilesDrawer document={filesDocument} onClose={() => setFilesDocument(null)} />
      <DocumentChunksDrawer document={chunksDocument} onClose={() => setChunksDocument(null)} />

      <SessionDrawer
        sessionId={trace?.session?.id ?? null}
        open={traceOpen && hasSession}
        onClose={closeTrace}
      />
      <Drawer
        title="Ingestion trace"
        open={traceOpen && !traceLoading && !hasSession}
        onClose={closeTrace}
      >
        <Empty
          description={
            trace?.job == null
              ? "This document has not been ingested yet."
              : "No trace was recorded for this ingestion run (tracing may have been disabled)."
          }
        />
      </Drawer>
    </Flex>
  );
}
