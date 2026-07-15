import { useEffect } from "react";
import { CopyOutlined } from "@ant-design/icons";
import { Alert, Button, Descriptions, Flex, Form, Input, Select, Spin, Tag, Typography, message } from "antd";
import { useNavigate, useParams } from "react-router-dom";
import Markdown from "../../../../components/common/Markdown";
import type { EscalationStatus } from "../../../../lib/types";
import { useEscalationDetail } from "../../_logic/useEscalationDetail";
import { STATUS_COLORS, STATUS_OPTIONS } from "../../_ui/constants";

interface EditValues {
  name: string;
  status: EscalationStatus;
}

// Renders EscalationOutput-shaped payloads (steps + final_answer) nicely, and
// falls back to pretty JSON for any other reply schema.
function ReplyView({ payload }: { payload: Record<string, unknown> }) {
  const steps = payload.steps;
  const finalAnswer = payload.final_answer;
  if (Array.isArray(steps) && typeof finalAnswer === "string") {
    return (
      <Flex vertical gap={8}>
        {steps.map((step, i) => (
          <div className="card" key={i}>
            <Typography.Text className="card-label">Step {i + 1}</Typography.Text>
            <Markdown text={String(step)} />
          </div>
        ))}
        <div className="card answer">
          <Typography.Text className="card-label">Final answer</Typography.Text>
          <Markdown text={finalAnswer} />
        </div>
      </Flex>
    );
  }
  return <pre style={{ whiteSpace: "pre-wrap" }}>{JSON.stringify(payload, null, 2)}</pre>;
}

export default function EscalationDetailPage() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const { detail, loading, error, saving, save } = useEscalationDetail(id);
  const [form] = Form.useForm<EditValues>();

  useEffect(() => {
    if (detail) form.setFieldsValue({ name: detail.name ?? "", status: detail.status });
  }, [detail, form]);

  if (loading) {
    return (
      <Flex align="center" justify="center" style={{ minHeight: 400 }}>
        <Spin size="large" />
      </Flex>
    );
  }

  if (!detail) {
    return (
      <Flex vertical gap={16} style={{ maxWidth: 900, margin: "0 auto" }}>
        <Alert type="error" message={error || "Escalation not found"} showIcon />
        <Button onClick={() => navigate("/admin/escalations")}>Back to list</Button>
      </Flex>
    );
  }

  async function handleFinish(values: EditValues) {
    await save({ name: values.name.trim() || null, status: values.status });
  }

  return (
    <Flex vertical gap={16} style={{ maxWidth: 900, margin: "0 auto" }}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Escalation
        </Typography.Title>
        <Button onClick={() => navigate("/admin/escalations")}>Back to list</Button>
      </Flex>

      <Descriptions bordered column={1} size="small">
        <Descriptions.Item label="Status">
          <Tag color={STATUS_COLORS[detail.status]}>{detail.status}</Tag>
        </Descriptions.Item>
        <Descriptions.Item label="Name">{detail.name || "—"}</Descriptions.Item>
        <Descriptions.Item label="Source">{detail.source}</Descriptions.Item>
        <Descriptions.Item label="Tool domain">{detail.tool_domain}</Descriptions.Item>
        <Descriptions.Item label="Created">
          {new Date(detail.created_at).toLocaleString()}
        </Descriptions.Item>
        <Descriptions.Item label="Model chain">{detail.model_chain.join(", ")}</Descriptions.Item>
      </Descriptions>

      <div className="card">
        <Flex align="center" justify="space-between">
          <Typography.Text className="card-label">Question</Typography.Text>
          <Button
            type="text"
            size="small"
            icon={<CopyOutlined />}
            onClick={() => {
              navigator.clipboard.writeText(detail.question);
              message.success("Question copied");
            }}
          />
        </Flex>
        <Markdown text={detail.question} />
      </div>

      <ReplyView payload={detail.reply_payload} />

      {error && <Alert type="error" message={error} showIcon />}

      <Form form={form} layout="vertical" onFinish={handleFinish}>
        <Form.Item name="name" label="Name (unique label)">
          <Input placeholder="e.g. integration-by-parts" allowClear />
        </Form.Item>
        <Form.Item name="status" label="Status" rules={[{ required: true }]}>
          <Select options={STATUS_OPTIONS} />
        </Form.Item>
        <Form.Item>
          <Button type="primary" htmlType="submit" loading={saving}>
            Save
          </Button>
        </Form.Item>
      </Form>
    </Flex>
  );
}
