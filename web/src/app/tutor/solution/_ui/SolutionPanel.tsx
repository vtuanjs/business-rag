import { Alert, Button, Flex, Form, Input, Typography } from "antd";
import Markdown from "../../../../components/common/Markdown";
import ImageAttachmentField from "../../../../components/common/ImageAttachmentField";
import { useImageAttachment } from "../../../../hooks/useImageAttachment";
import { useSolution } from "../_logic/useSolution";

// Defensive backstop: the final answer is meant to already carry $...$/$$...$$
// delimiters (see SolutionModule's prompt), but if the model ever omits them,
// wrap the whole answer so KaTeX still renders it instead of showing raw LaTeX.
const MATH_DELIMITER_RE = /\$|\\\(|\\\[/;

// Mirrors QuestionRequest's Field(max_length=...) in src/api/schemas.py —
// keep in sync; the backend limit is what actually enforces this.
const MAX_QUESTION_LENGTH = 8000;

function ensureMathDelimited(text: string): string {
  if (!text || MATH_DELIMITER_RE.test(text)) return text;
  return `$${text}$`;
}

function Card({ label, content, variant }: { label: string; content: string; variant?: string }) {
  return (
    <div className={`card${variant ? ` ${variant}` : ""}`}>
      <Typography.Text className="card-label">{label}</Typography.Text>
      <Markdown text={content} />
    </div>
  );
}

interface SolutionFormValues {
  question: string;
}

interface SolutionPanelProps {
  grade?: string | null;
  school?: string | null;
}

export default function SolutionPanel({ grade, school }: SolutionPanelProps) {
  const { submit, loading, error, solution } = useSolution(grade, school);
  const image = useImageAttachment();

  function handleFinish(values: SolutionFormValues) {
    submit({ ...values, image_path: image.path });
    image.clear();
  }

  return (
    <Flex vertical gap={16} className="panel-body">
      <Form layout="vertical" name="solution" onFinish={handleFinish}>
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
        <ImageAttachmentField image={image} />
        <Form.Item>
          <Button type="primary" htmlType="submit" loading={loading}>
            Get worked solution
          </Button>
        </Form.Item>
      </Form>

      {error && <Alert type="error" message={error} showIcon />}

      {solution && (
        <Flex vertical gap={12}>
          <Card label="Approach" content={solution.overview} />
          {solution.steps.map((step, i) => (
            <Card key={i} label={`Step ${i + 1}`} content={step} />
          ))}
          <Card
            label="Final answer"
            content={ensureMathDelimited(solution.final_answer)}
            variant="answer"
          />
        </Flex>
      )}
    </Flex>
  );
}
