import { useState } from "react";
import { DeleteOutlined, UploadOutlined } from "@ant-design/icons";
import {
  Alert,
  Button,
  Flex,
  Form,
  Input,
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
import type { DocumentResponse } from "../../../lib/types";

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
  const { documents, loading, uploading, error, upload, remove } = useDocumentUpload();
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [form] = Form.useForm<UploadFormValues>();

  async function handleUpload(values: UploadFormValues) {
    const file = fileList[0]?.originFileObj;
    if (!file) {
      message.error("Choose a file to upload");
      return;
    }
    const document = await upload(file, values.title?.trim() || null);
    if (document) {
      message.success(`Queued "${document.title || document.source_uri}" for ingestion`);
      form.resetFields();
      setFileList([]);
    }
  }

  async function handleDelete(document: DocumentResponse) {
    setDeletingId(document.id);
    try {
      await remove(document.id);
      message.success(`Deleted "${document.title || document.source_uri}"`);
    } catch (err) {
      message.error(String((err as Error).message || err));
    } finally {
      setDeletingId(null);
    }
  }

  const columns: ColumnsType<DocumentResponse> = [
    { title: "Title", dataIndex: "title", render: (value: string | null) => value || "—" },
    { title: "Source", dataIndex: "source_uri", ellipsis: true },
    { title: "Mime", dataIndex: "mime", width: 220, render: (value: string | null) => value || "—" },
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
      width: 80,
      render: (_, document) => (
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
      ),
    },
  ];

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

      <Form<UploadFormValues> form={form} layout="inline" onFinish={handleUpload}>
        <Form.Item name="title" style={{ minWidth: 260 }}>
          <Input placeholder="Title (optional)" />
        </Form.Item>
        <Form.Item required style={{ marginBottom: 0 }}>
          <Upload
            fileList={fileList}
            beforeUpload={() => false}
            onChange={({ fileList: next }) => setFileList(next.slice(-1))}
            maxCount={1}
            accept={ACCEPTED_EXTENSIONS}
          >
            <Button icon={<UploadOutlined />}>Choose file</Button>
          </Upload>
        </Form.Item>
        <Form.Item style={{ marginBottom: 0 }}>
          <Button type="primary" htmlType="submit" loading={uploading}>
            Upload &amp; ingest
          </Button>
        </Form.Item>
      </Form>

      <Table<DocumentResponse>
        rowKey="id"
        columns={columns}
        dataSource={documents}
        loading={loading}
        pagination={false}
        locale={{ emptyText: "No documents uploaded yet" }}
      />
    </Flex>
  );
}
