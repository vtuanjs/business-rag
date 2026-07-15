import { Descriptions, Drawer, Tag, Tooltip, Typography } from "antd";
import type { CriterionInfo, EvalCaseType } from "../../../lib/types";

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// Read-only detail view of one criterion — opened from a row click in
// CriteriaTab's list. Same fields the case detail drawer's criterion rows
// show, just full-width and on their own.
export default function CriterionDetailDrawer({
  criterion,
  onClose,
}: {
  criterion: CriterionInfo | null;
  onClose: () => void;
}) {
  return (
    <Drawer
      open={criterion !== null}
      onClose={onClose}
      width={600}
      title={criterion ? <span style={{ fontFamily: "monospace" }}>{criterion.name}</span> : "Criterion"}
    >
      {criterion && (
        <Descriptions bordered column={1} size="small">
          <Descriptions.Item label="Type">
            <Tag color={CASE_TYPE_COLORS[criterion.case_type]}>
              {CASE_TYPE_LABELS[criterion.case_type]}
            </Tag>
          </Descriptions.Item>
          <Descriptions.Item label="Threshold">
            {criterion.threshold != null ? (
              <Tooltip title="Minimum acceptable mean score across a run (evals.runner.CRITERION_THRESHOLDS)">
                {criterion.threshold.toFixed(2)}
              </Tooltip>
            ) : (
              "—"
            )}
          </Descriptions.Item>
          <Descriptions.Item label="Description">
            <Typography.Text>
              {criterion.description || "No description available for this criterion."}
            </Typography.Text>
          </Descriptions.Item>
        </Descriptions>
      )}
    </Drawer>
  );
}
