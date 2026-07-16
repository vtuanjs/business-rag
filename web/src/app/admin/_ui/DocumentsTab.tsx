import { useState } from "react";
import { UploadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Form, Input, Table, Tag, Typography, Upload, message } from "antd";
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
// There's no `GET /documents` list route yet, so this table is only ever
// this browser session's uploads, each frozen at its initial PENDING status
// — see useDocumentUpload's docstring for why polling isn't possible today.
export default function DocumentsTab() {
  const { documents, uploading, error, upload } = useDocumentUpload();
  const [fileList, setFileList] = useState<UploadFile[]>([]);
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
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Documents
      </Typography.Title>
      <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
        Upload a document to add it to the shared knowledge base. Ingestion (parse, chunk, embed) runs
        in the background — this page shows each upload's initial status only, since the backend does
        not yet expose a way to list documents or poll a document's status after the fact.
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
        pagination={false}
        locale={{ emptyText: "No documents uploaded this session" }}
      />
    </Flex>
  );
}
