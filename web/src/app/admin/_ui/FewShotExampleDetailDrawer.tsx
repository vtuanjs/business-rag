import { useState } from "react";
import { Alert, Descriptions, Drawer, Flex, Segmented, Spin, Typography } from "antd";
import Markdown from "../../../components/common/Markdown";
import { useFewShotExampleDetail } from "../_logic/useFewShotExamples";

type ViewMode = "rendered" | "raw";

const RAW_STYLE: React.CSSProperties = {
  whiteSpace: "pre-wrap",
  fontFamily: "monospace",
  fontSize: 12,
  background: "rgba(127, 127, 127, 0.08)",
  padding: 12,
  borderRadius: 6,
};

// Either shows the LaTeX/Markdown source verbatim (`raw`, easy to copy) or
// rendered through the same `Markdown` component chat/hints/solution use
// (`rendered`) — banked examples are full of $...$ math that's unreadable as
// raw text (e.g. "Solve $x^2 - 16 = 0$").
function TextField({ text, mode }: { text: string; mode: ViewMode }) {
  return mode === "rendered" ? <Markdown text={text} /> : <pre style={RAW_STYLE}>{text}</pre>;
}

function HintOutputView({ hints, mode }: { hints: string[]; mode: ViewMode }) {
  return (
    <Flex vertical gap={8}>
      {hints.map((hint, i) => (
        <div key={i}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            Hint {i + 1}
          </Typography.Text>
          <TextField text={hint} mode={mode} />
        </div>
      ))}
    </Flex>
  );
}

function SolutionOutputView({
  overview,
  steps,
  finalAnswer,
  mode,
}: {
  overview: string;
  steps: string[];
  finalAnswer: string;
  mode: ViewMode;
}) {
  return (
    <Flex vertical gap={8}>
      <div>
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          Overview
        </Typography.Text>
        <TextField text={overview} mode={mode} />
      </div>
      {steps.map((step, i) => (
        <div key={i}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            Step {i + 1}
          </Typography.Text>
          <TextField text={step} mode={mode} />
        </div>
      ))}
      <div>
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          Final answer
        </Typography.Text>
        <TextField text={finalAnswer} mode={mode} />
      </div>
    </Flex>
  );
}

// Read-only detail view for one banked few-shot example — opened from a row
// click in FewShotExamplesTab (list-drives-drawer pattern, mirroring
// PromptDetailDrawer). Shows whichever of hint_output/solution_output is
// populated (a question may have either, both, or neither yet).
export default function FewShotExampleDetailDrawer({
  exampleKey,
  onClose,
}: {
  exampleKey: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useFewShotExampleDetail(exampleKey);
  const [mode, setMode] = useState<ViewMode>("rendered");

  const hints = detail?.hint_output?.hints;
  const overview = detail?.solution_output?.overview;
  const steps = detail?.solution_output?.steps;
  const finalAnswer = detail?.solution_output?.final_answer;

  return (
    <Drawer
      open={exampleKey !== null}
      onClose={onClose}
      width={720}
      title={exampleKey ? `Example — ${exampleKey}` : "Example"}
      extra={
        detail && (
          <Segmented
            size="small"
            value={mode}
            onChange={(value) => setMode(value as ViewMode)}
            options={[
              { label: "LaTeX", value: "rendered" },
              { label: "Raw", value: "raw" },
            ]}
          />
        )
      }
    >
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label="Question">
              <TextField text={detail.question} mode={mode} />
            </Descriptions.Item>
            <Descriptions.Item label="Content hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.content_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last updated">
              {new Date(detail.updated_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>

          {Array.isArray(hints) && (
            <div>
              <Typography.Title level={5}>Hint output</Typography.Title>
              <HintOutputView hints={hints as string[]} mode={mode} />
            </div>
          )}

          {typeof overview === "string" &&
            Array.isArray(steps) &&
            typeof finalAnswer === "string" && (
              <div>
                <Typography.Title level={5}>Solution output</Typography.Title>
                <SolutionOutputView
                  overview={overview}
                  steps={steps as string[]}
                  finalAnswer={finalAnswer}
                  mode={mode}
                />
              </div>
            )}
        </Flex>
      )}
    </Drawer>
  );
}
