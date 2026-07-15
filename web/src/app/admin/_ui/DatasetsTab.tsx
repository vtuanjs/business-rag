import { useState } from "react";
import { DeleteOutlined, DownloadOutlined, UploadOutlined } from "@ant-design/icons";
import {
  Alert,
  Button,
  Dropdown,
  Flex,
  Form,
  Input,
  Modal,
  Select,
  Table,
  Typography,
  Upload,
  message,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import type { UploadFile } from "antd/es/upload/interface";
import { useNavigate } from "react-router-dom";
import { downloadFile, postFormData, sendNoContent } from "../../../lib/api";
import type { DatasetFormat, DatasetImportResponse, EvalSuiteSummary } from "../../../lib/types";
import { useEvalSuites } from "../_logic/useEvalSuites";

const GOLDEN_SET_NAME = "golden-set";

const EXPORT_FORMATS: DatasetFormat[] = ["yaml", "csv", "json"];

interface ImportFormValues {
  name: string;
  description?: string;
  format?: DatasetFormat;
}

// Admin-facing dataset management: lists every eval suite (the code-sourced
// `golden-set` plus any admin-imported datasets), and lets an admin import a
// new dataset from a YAML/CSV/JSON file or export/delete an existing one.
// `golden-set` stays read-only/code-sourced — import can't collide with its
// name and it can't be deleted, mirrored by the backend's own guard.
export default function DatasetsTab() {
  const navigate = useNavigate();
  const { suites, loading, error, reload } = useEvalSuites();
  const [importOpen, setImportOpen] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [form] = Form.useForm<ImportFormValues>();

  async function handleImport(values: ImportFormValues) {
    const file = fileList[0]?.originFileObj;
    if (!file) {
      setImportError("Choose a file to import");
      return;
    }
    setImporting(true);
    setImportError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("name", values.name);
      if (values.description) formData.append("description", values.description);
      if (values.format) formData.append("format", values.format);
      const result = await postFormData<DatasetImportResponse>("/admin/datasets/import", formData);
      message.success(`Imported ${result.imported_count} case(s) into "${result.suite.name}"`);
      setImportOpen(false);
      form.resetFields();
      setFileList([]);
      reload();
    } catch (err) {
      setImportError(String((err as Error).message || err));
    } finally {
      setImporting(false);
    }
  }

  async function handleExport(suite: EvalSuiteSummary, format: DatasetFormat) {
    try {
      await downloadFile(`/admin/datasets/${suite.id}/export?format=${format}`, `${suite.name}.${format}`);
    } catch (err) {
      message.error(String((err as Error).message || err));
    }
  }

  async function handleDelete(suite: EvalSuiteSummary) {
    try {
      await sendNoContent(`/admin/datasets/${suite.id}`, "DELETE");
      message.success(`Deleted "${suite.name}"`);
      reload();
    } catch (err) {
      message.error(String((err as Error).message || err));
    }
  }

  const columns: ColumnsType<EvalSuiteSummary> = [
    { title: "Name", dataIndex: "name" },
    { title: "Description", dataIndex: "description", ellipsis: true },
    {
      title: "Synced",
      dataIndex: "synced_at",
      width: 200,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "",
      key: "actions",
      width: 140,
      render: (_, suite) => (
        <Flex gap={8} onClick={(e) => e.stopPropagation()}>
          <Dropdown
            menu={{
              items: EXPORT_FORMATS.map((format) => ({ key: format, label: format.toUpperCase() })),
              onClick: ({ key }) => handleExport(suite, key as DatasetFormat),
            }}
          >
            <Button size="small" icon={<DownloadOutlined />} />
          </Dropdown>
          <Button
            size="small"
            icon={<DeleteOutlined />}
            danger
            disabled={suite.name === GOLDEN_SET_NAME}
            onClick={() =>
              Modal.confirm({
                title: `Delete dataset "${suite.name}"?`,
                content: "This permanently removes the suite and its cases.",
                okButtonProps: { danger: true },
                onOk: () => handleDelete(suite),
              })
            }
          />
        </Flex>
      ),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex justify="space-between" align="center">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Datasets
        </Typography.Title>
        <Button type="primary" icon={<UploadOutlined />} onClick={() => setImportOpen(true)}>
          Import dataset
        </Button>
      </Flex>
      {error && <Alert type="error" message={error} showIcon />}
      <Table<EvalSuiteSummary>
        rowKey="id"
        columns={columns}
        dataSource={suites}
        loading={loading}
        pagination={false}
        onRow={(suite) => ({
          onClick: () => navigate(`/admin/datasets/${suite.id}`),
          style: { cursor: "pointer" },
        })}
      />
      <Modal
        title="Import dataset"
        open={importOpen}
        onCancel={() => setImportOpen(false)}
        onOk={() => form.submit()}
        confirmLoading={importing}
        okText="Import"
      >
        <Form<ImportFormValues> form={form} layout="vertical" onFinish={handleImport}>
          {importError && <Alert type="error" message={importError} showIcon style={{ marginBottom: 16 }} />}
          <Form.Item name="name" label="Name" rules={[{ required: true, message: "Required" }]}>
            <Input placeholder="e.g. math-grade5-basics" />
          </Form.Item>
          <Form.Item name="description" label="Description">
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item name="format" label="Format" tooltip="Inferred from the file extension if left blank">
            <Select
              allowClear
              options={EXPORT_FORMATS.map((format) => ({ value: format, label: format.toUpperCase() }))}
            />
          </Form.Item>
          <Form.Item label="File" required>
            <Upload
              fileList={fileList}
              beforeUpload={() => false}
              onChange={({ fileList: next }) => setFileList(next.slice(-1))}
              maxCount={1}
              accept=".yaml,.yml,.csv,.json"
            >
              <Button icon={<UploadOutlined />}>Choose file</Button>
            </Upload>
          </Form.Item>
        </Form>
      </Modal>
    </Flex>
  );
}
