import { Alert, Button, Flex, Form, Input, List, Typography } from "antd";
import Markdown from "../../../../components/common/Markdown";
import ImageAttachmentField from "../../../../components/common/ImageAttachmentField";
import { useImageAttachment } from "../../../../hooks/useImageAttachment";
import { useHints } from "../_logic/useHints";

// Mirrors QuestionRequest's Field(max_length=...) in src/api/schemas.py —
// keep in sync; the backend limit is what actually enforces this.
const MAX_QUESTION_LENGTH = 8000;
const MAX_STUDENT_ATTEMPT_LENGTH = 8000;

interface HintsFormValues {
  question: string;
  student_attempt?: string;
}

interface HintsPanelProps {
  grade?: string | null;
  school?: string | null;
}

export default function HintsPanel({ grade, school }: HintsPanelProps) {
  const { submit, loading, error, hints } = useHints(grade, school);
  const image = useImageAttachment();

  function handleFinish(values: HintsFormValues) {
    submit({ ...values, image_path: image.path });
    image.clear();
  }

  return (
    <Flex vertical gap={16} className="panel-body">
      <Form layout="vertical" name="hints" onFinish={handleFinish}>
        <Form.Item
          name="question"
          label="Question"
          rules={[{ required: true, message: "Enter a question" }]}
        >
          <Input.TextArea
            rows={3}
            placeholder="e.g. Solve x² − 5x + 6 = 0"
            maxLength={MAX_QUESTION_LENGTH}
            showCount
          />
        </Form.Item>
        <Form.Item name="student_attempt" label="Your attempt so far (optional)">
          <Input.TextArea
            rows={2}
            placeholder="What have you tried?"
            maxLength={MAX_STUDENT_ATTEMPT_LENGTH}
            showCount
          />
        </Form.Item>
        <ImageAttachmentField image={image} />
        <Form.Item>
          <Button type="primary" htmlType="submit" loading={loading}>
            Get hints
          </Button>
        </Form.Item>
      </Form>

      {error && <Alert type="error" message={error} showIcon />}

      {hints && (
        <List
          className="cards"
          dataSource={hints}
          renderItem={(hint, i) => (
            <List.Item className="card">
              <Flex vertical style={{ width: "100%" }}>
                <Typography.Text className="card-label">Hint {i + 1}</Typography.Text>
                <Markdown text={hint} />
              </Flex>
            </List.Item>
          )}
        />
      )}
    </Flex>
  );
}
