import { Descriptions, Drawer, Empty, Flex, Spin, Tag, Tooltip, Typography } from "antd";
import Markdown from "../../../components/common/Markdown";
import type { CriterionInfo, EvalCaseSummary, EvalCaseType } from "../../../lib/types";
import { useCriteria } from "../_logic/useCriteria";

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// One criterion row within the Criteria section — name + kind + threshold on
// one line, its check/rubric description underneath. `info` is undefined
// while /admin/evals/criteria is still loading or the name isn't in the
// fixed vocabulary (e.g. a stale case referencing a removed criterion).
function CriterionRow({ name, info }: { name: string; info: CriterionInfo | undefined }) {
  return (
    <div className="card" style={{ padding: 12 }}>
      <Flex align="center" gap={8} wrap="wrap">
        <Typography.Text strong style={{ fontFamily: "monospace" }}>
          {name}
        </Typography.Text>
        {info && (
          <Tag color={CASE_TYPE_COLORS[info.case_type]} style={{ marginInlineEnd: 0 }}>
            {CASE_TYPE_LABELS[info.case_type]}
          </Tag>
        )}
        {info?.threshold != null && (
          <Tooltip title="Minimum acceptable mean score across a run (evals.runner.CRITERION_THRESHOLDS)">
            <Tag style={{ marginInlineEnd: 0 }}>{`threshold ${info.threshold.toFixed(2)}`}</Tag>
          </Tooltip>
        )}
      </Flex>
      <Typography.Text type="secondary" style={{ display: "block", marginTop: 6 }}>
        {info?.description || "No description available for this criterion."}
      </Typography.Text>
    </div>
  );
}

// Read-only detail view of one eval case's own fields (question, expected
// answer/tool, criteria) — opened from a row click in the dataset detail
// page's case list. Run history lives in EvaluateTab's EvalCaseDrawer, a
// separate concern (this drawer never triggers a run).
export default function EvalCaseDetailDrawer({
  eCase,
  onClose,
}: {
  eCase: EvalCaseSummary | null;
  onClose: () => void;
}) {
  const { criteria, loading: criteriaLoading } = useCriteria();
  const criteriaByName = new Map(criteria.map((c) => [c.name, c]));

  return (
    <Drawer open={eCase !== null} onClose={onClose} width={700} title={eCase ? eCase.case_id : "Case"}>
      {eCase && (
        <Flex vertical gap={16}>
          <Descriptions bordered column={1} size="small">
            <Descriptions.Item label="Task">{eCase.task}</Descriptions.Item>
            <Descriptions.Item label="Type">
              <Tag color={CASE_TYPE_COLORS[eCase.case_type]}>{CASE_TYPE_LABELS[eCase.case_type]}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="Expected tool">{eCase.expected_tool || "—"}</Descriptions.Item>
            <Descriptions.Item label="Expected tool domain">
              {eCase.expected_tool_domain || "—"}
            </Descriptions.Item>
          </Descriptions>

          <div>
            <Typography.Text className="card-label">{`Criteria (${eCase.criteria.length})`}</Typography.Text>
            {criteriaLoading ? (
              <Flex justify="center" style={{ marginTop: 12 }}>
                <Spin size="small" />
              </Flex>
            ) : eCase.criteria.length === 0 ? (
              <Empty description="No criteria" image={Empty.PRESENTED_IMAGE_SIMPLE} />
            ) : (
              <Flex vertical gap={8} style={{ marginTop: 8 }}>
                {eCase.criteria.map((c) => (
                  <CriterionRow key={c} name={c} info={criteriaByName.get(c)} />
                ))}
              </Flex>
            )}
          </div>

          <div className="card">
            <Typography.Text className="card-label">Question</Typography.Text>
            <Markdown text={eCase.question} />
          </div>

          {eCase.expected_answer && (
            <div className="card answer">
              <Typography.Text className="card-label">Expected answer</Typography.Text>
              <Markdown text={eCase.expected_answer} />
            </div>
          )}
        </Flex>
      )}
    </Drawer>
  );
}
