import { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Alert, Button, Flex, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import RefreshControl from "../../../components/common/RefreshControl";
import type { EvalCaseStatusSummary, EvalCaseStatusValue, EvalCaseType } from "../../../lib/types";
import { useEvalSuites } from "../_logic/useEvalSuites";
import { useEvalCaseStatuses } from "../_logic/useEvalCaseStatuses";
import { useEvalTrigger } from "../_logic/useEvalTrigger";
import EvalCaseDrawer from "./EvalCaseDrawer";
import SessionDrawer from "./SessionDrawer";

const CASE_STATUS_COLORS: Record<EvalCaseStatusValue, string> = {
  NEVER_RUN: "default",
  RUNNING: "gold",
  PASSED: "green",
  FAILED: "red",
};

const CASE_STATUS_LABELS: Record<EvalCaseStatusValue, string> = {
  NEVER_RUN: "Never run",
  RUNNING: "In progress",
  PASSED: "Passed",
  FAILED: "Failed",
};

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// The selected dataset (suite) lives in the URL (?dataset=<suiteId>) so a
// link to /admin/evaluate?dataset=... reopens the same suite — shareable,
// and survives a page reload (including the auto-reload after a run).
const DATASET_PARAM = "dataset";

// After triggering a run, the run button is disabled for this many seconds
// (with a countdown) to discourage double-triggering the same suite/cases
// before the first run has had a chance to register — the page then does a
// full reload so every panel (case statuses, run history) reflects it.
const RUN_COOLDOWN_SECONDS = 5;

// Test-case-first Evaluate view: pick a suite, see every test case with its
// latest status, select one or many (or none = all) and run them against a
// chosen model/judge, then drill into one case's full run history via
// EvalCaseDrawer (ADR 0008's "Evaluate" tab).
export default function EvaluateTab() {
  const { suites, models, loading: suitesLoading, error: suitesError } = useEvalSuites();
  const [searchParams, setSearchParams] = useSearchParams();
  const suiteId = searchParams.get(DATASET_PARAM);
  const setSuiteId = useCallback(
    (id: string | null) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (id) next.set(DATASET_PARAM, id);
          else next.delete(DATASET_PARAM);
          return next;
        },
        { replace: true }
      );
    },
    [setSearchParams]
  );
  const [model, setModel] = useState<string | null>(null);
  const [judgeModel, setJudgeModel] = useState<string | null>(null);
  const [selectedCaseIds, setSelectedCaseIds] = useState<string[]>([]);
  const [openCaseId, setOpenCaseId] = useState<string | null>(null);
  const [openSessionId, setOpenSessionId] = useState<string | null>(null);
  // null = no cooldown in progress; otherwise seconds remaining until the
  // page reloads (see RUN_COOLDOWN_SECONDS).
  const [cooldown, setCooldown] = useState<number | null>(null);

  const {
    items: cases,
    hasMore,
    total,
    loading: casesLoading,
    error: casesError,
    offset,
    pageSize,
    goToPage,
    reload,
    resetPage,
  } = useEvalCaseStatuses(suiteId);
  const { triggering, error: triggerError, trigger } = useEvalTrigger();

  // Default to the first suite once loaded when the URL doesn't already
  // name one (or names one that no longer exists — e.g. a deleted
  // dataset) — so the case list isn't blank on first render, and a stale
  // ?dataset= link still resolves to something usable.
  useEffect(() => {
    if (suites.length === 0) return;
    if (suiteId && suites.some((s) => s.id === suiteId)) return;
    setSuiteId(suites[0].id);
  }, [suiteId, suites, setSuiteId]);

  // Ticks the cooldown down every second, then reloads the whole page once
  // it hits zero — a plain `reload()` of the case list wouldn't also refresh
  // the run-history views elsewhere on the page.
  useEffect(() => {
    if (cooldown === null) return;
    if (cooldown <= 0) {
      window.location.reload();
      return;
    }
    const timer = setTimeout(() => setCooldown((c) => (c ?? 0) - 1), 1000);
    return () => clearTimeout(timer);
  }, [cooldown]);

  async function handleRun() {
    if (!suiteId || cooldown !== null) return;
    const ok = await trigger({
      suite_id: suiteId,
      model: model || null,
      judge_model: judgeModel || null,
      case_ids: selectedCaseIds.length ? selectedCaseIds : null,
    });
    if (ok) {
      setSelectedCaseIds([]);
      await reload();
      setCooldown(RUN_COOLDOWN_SECONDS);
    }
  }

  const columns: ColumnsType<EvalCaseStatusSummary> = [
    {
      title: "Case",
      dataIndex: "case_id",
      width: 320,
      render: (value: string) => <IdCell value={value} />,
    },
    { title: "Task", dataIndex: "task", width: 100 },
    { title: "Question", dataIndex: "question", width: 400, ellipsis: true },
    {
      title: "Criteria",
      dataIndex: "criteria",
      width: 260,
      render: (criteria: string[]) => (
        <Flex wrap="wrap" gap={4}>
          {criteria.map((c) => (
            <Tag key={c} style={{ marginInlineEnd: 0 }}>
              {c}
            </Tag>
          ))}
        </Flex>
      ),
    },
    {
      title: "Type",
      dataIndex: "case_type",
      width: 110,
      render: (caseType: EvalCaseType) => (
        <Tag color={CASE_TYPE_COLORS[caseType]}>{CASE_TYPE_LABELS[caseType]}</Tag>
      ),
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 130,
      render: (status: EvalCaseStatusValue) => (
        <Tag color={CASE_STATUS_COLORS[status]}>{CASE_STATUS_LABELS[status]}</Tag>
      ),
    },
    {
      title: "Last run",
      dataIndex: "last_run_started_at",
      width: 180,
      render: (value: string | null) => (value ? new Date(value).toLocaleString() : "—"),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Evaluations
      </Typography.Title>
      {suitesError && <Alert type="error" message={suitesError} showIcon />}
      <Flex gap={12} wrap="wrap" align="center">
        <Select
          placeholder="Suite"
          style={{ minWidth: 220 }}
          loading={suitesLoading}
          value={suiteId ?? undefined}
          options={suites.map((s) => ({ value: s.id, label: s.name }))}
          onChange={(value) => {
            setSuiteId(value);
            setSelectedCaseIds([]);
            resetPage();
          }}
        />
        <Select
          allowClear
          showSearch
          placeholder="Model under test (optional — settings-driven if unset)"
          style={{ minWidth: 320 }}
          value={model ?? undefined}
          options={models.map((m) => ({ value: m, label: m }))}
          onChange={(value) => setModel((value as string) ?? null)}
        />
        <Select
          allowClear
          showSearch
          placeholder="Judge model (optional)"
          style={{ minWidth: 260 }}
          value={judgeModel ?? undefined}
          options={models.map((m) => ({ value: m, label: m }))}
          onChange={(value) => setJudgeModel((value as string) ?? null)}
        />
        <Button
          type="primary"
          disabled={!suiteId || cooldown !== null}
          loading={triggering}
          onClick={handleRun}
        >
          {cooldown !== null
            ? `Refreshing in ${cooldown}s…`
            : selectedCaseIds.length
              ? `Run selected (${selectedCaseIds.length})`
              : "Run all"}
        </Button>
        <RefreshControl onRefresh={reload} loading={casesLoading} disabled={!suiteId} />
      </Flex>

      {(casesError || triggerError) && (
        <Alert type="error" message={casesError || triggerError} showIcon />
      )}

      <BaseTable<EvalCaseStatusSummary>
        rowKey="case_id"
        loading={casesLoading}
        columns={columns}
        dataSource={cases}
        reorderableColumns
        storageKey="admin-evaluate-cases-columns"
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: cases.length,
          total,
          onPageChange: goToPage,
        }}
        rowSelection={{
          selectedRowKeys: selectedCaseIds,
          onChange: (keys) => setSelectedCaseIds(keys as string[]),
        }}
        onRow={(record) => ({
          onClick: () => setOpenCaseId(record.case_id),
          style: { cursor: "pointer" },
        })}
      />

      <EvalCaseDrawer
        suiteId={suiteId}
        caseId={openCaseId}
        paused={openSessionId !== null}
        onClose={() => {
          setOpenCaseId(null);
          reload();
        }}
        onOpenSession={(sessionId) => {
          setOpenSessionId(sessionId);
        }}
      />
      <SessionDrawer
        sessionId={openSessionId}
        open={openSessionId !== null}
        onClose={() => setOpenSessionId(null)}
      />
    </Flex>
  );
}
