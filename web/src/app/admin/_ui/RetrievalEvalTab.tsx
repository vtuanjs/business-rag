import { useState } from "react";
import {
  Alert,
  Button,
  Card,
  Col,
  Divider,
  Flex,
  Form,
  Input,
  InputNumber,
  Row,
  Select,
  Typography,
  Upload,
  message,
} from "antd";
import { InboxOutlined, ThunderboltOutlined } from "@ant-design/icons";
import type { UploadFile } from "antd";
import RefreshControl from "../../../components/common/RefreshControl";
import type { RetrievalRunConfig, TriggerRetrievalEvalRunRequest } from "../../../lib/types";
import { importRetrievalDataset, useRetrievalDatasets } from "../_logic/useRetrievalDatasets";
import { useRetrievalEvalTrigger } from "../_logic/useRetrievalEvalTrigger";
import RetrievalEvalRunDrawer from "./RetrievalEvalRunDrawer";

// The retrieval config knobs an admin can override per run. Each is left
// undefined unless touched, so an untouched form runs against the live server
// settings — "omitted means use the server's value" is the whole contract that
// makes an A/B honest (see api.schemas.RetrievalRunConfigSchema).
// `k_values` is rendered as a tags Select, so the form hands back string[]
// (e.g. ["1", "5", "10"]) — not the comma string the user typed.
type ConfigFormValues = RetrievalRunConfig & { k_values?: string[] };

// Tri-state, deliberately not a Switch: a Switch is binary, so an untouched one
// would render "off" while actually meaning "use the server's value" — exactly
// the distinction an honest A/B depends on. Cleared (undefined) = server value.
const TOGGLE_OPTIONS = [
  { value: true, label: "On" },
  { value: false, label: "Off" },
];

function parseKValues(raw: string[] | undefined): number[] | null {
  if (!raw?.length) return null;
  const parsed = raw
    .flatMap((part) => part.split(","))
    .map((part) => Number(part.trim()))
    .filter((n) => Number.isInteger(n) && n > 0);
  return parsed.length ? parsed : null;
}

// Retrieval evaluation (ADR 0018): import a labelled query -> relevant-chunk
// dataset, then run it through the real dense+sparse+graph+rerank pipeline with
// a per-run config override and compare IR metrics (recall@k / MRR / nDCG)
// across runs. This is the "measure before you tune" surface — flip one knob,
// run twice, compare — rather than guessing at retrieval changes.
export default function RetrievalEvalTab() {
  const { datasets, loading, error, reload } = useRetrievalDatasets();
  const { triggering, error: triggerError, trigger } = useRetrievalEvalTrigger();
  const [form] = Form.useForm<ConfigFormValues>();
  const [suiteId, setSuiteId] = useState<string | null>(null);
  const [openRunId, setOpenRunId] = useState<string | null>(null);

  // Import form state
  const [importName, setImportName] = useState("");
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [importing, setImporting] = useState(false);

  async function handleImport() {
    const file = fileList[0]?.originFileObj;
    if (!importName.trim() || !file) {
      message.warning("A name and a file are both required");
      return;
    }
    setImporting(true);
    try {
      const result = await importRetrievalDataset(importName.trim(), file);
      message.success(`Imported ${result.imported_count} case(s)`);
      setImportName("");
      setFileList([]);
      await reload();
      setSuiteId(result.suite.id);
    } catch (err) {
      message.error(String(err));
    } finally {
      setImporting(false);
    }
  }

  async function handleRun() {
    if (!suiteId) {
      message.warning("Pick a dataset first");
      return;
    }
    const values = form.getFieldsValue();
    const { k_values, ...config } = values;
    // Strip untouched (undefined/null) knobs — only overrides the admin
    // actually set should reach the run's config snapshot.
    const cleaned = Object.fromEntries(
      Object.entries(config).filter(([, v]) => v !== undefined && v !== null),
    ) as RetrievalRunConfig;
    const body: TriggerRetrievalEvalRunRequest = { suite_id: suiteId, config: cleaned };
    const parsedK = parseKValues(k_values);
    if (parsedK) body.k_values = parsedK;

    const run = await trigger(body);
    if (run) {
      message.success("Run started");
      setOpenRunId(run.id);
    }
  }

  const selected = datasets.find((d) => d.id === suiteId) ?? null;

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Retrieval eval
        </Typography.Title>
        <RefreshControl onRefresh={reload} loading={loading} />
      </Flex>

      <Typography.Paragraph type="secondary" style={{ margin: 0 }}>
        Score the real retrieval pipeline against a labelled query → relevant-chunk set. Override a
        knob below and run the same dataset twice to A/B it — each run records the config it used.
      </Typography.Paragraph>

      {error && <Alert type="error" message={error} showIcon />}
      {triggerError && <Alert type="error" message={triggerError} showIcon />}

      <Card title="Import dataset" size="small">
        <Flex vertical gap={12}>
          <Upload.Dragger
            maxCount={1}
            beforeUpload={() => false}
            fileList={fileList}
            onChange={({ fileList: next }) => setFileList(next.slice(-1))}
            accept=".yaml,.yml,.json,.csv"
          >
            <p className="ant-upload-drag-icon">
              <InboxOutlined />
            </p>
            <p className="ant-upload-text">YAML / JSON / CSV of {"{id, query, relevant_chunk_ids}"}</p>
          </Upload.Dragger>
          <Flex gap={8}>
            <Input
              style={{ flex: 1 }}
              placeholder="Dataset name"
              value={importName}
              onChange={(e) => setImportName(e.target.value)}
              onPressEnter={handleImport}
            />
            <Button type="primary" loading={importing} onClick={handleImport}>
              Import
            </Button>
          </Flex>
        </Flex>
      </Card>

      <Card title="Run" size="small">
        <Flex vertical gap={12}>
          <Select
            style={{ maxWidth: 420 }}
            placeholder="Select a dataset"
            loading={loading}
            value={suiteId ?? undefined}
            onChange={setSuiteId}
            options={datasets.map((d) => ({
              value: d.id,
              label: `${d.name} (${d.case_count} case${d.case_count === 1 ? "" : "s"})`,
            }))}
          />

          <Divider orientation="left" plain style={{ margin: "4px 0" }}>
            Config overrides — untouched knobs use the server&apos;s live settings
          </Divider>

          <Form form={form} layout="vertical" size="small">
            <Row gutter={16}>
              <Col span={6}>
                <Form.Item name="query_expansion_enabled" label="Query expansion">
                  <Select allowClear placeholder="server" options={TOGGLE_OPTIONS} />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="hyde_enabled" label="HyDE">
                  <Select allowClear placeholder="server" options={TOGGLE_OPTIONS} />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="graph_retrieval_enabled" label="Graph channel">
                  <Select allowClear placeholder="server" options={TOGGLE_OPTIONS} />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="query_expansion_max_queries" label="Max expansions">
                  <InputNumber min={0} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
            </Row>
            <Row gutter={16}>
              <Col span={6}>
                <Form.Item name="retrieval_dense_limit" label="Dense limit">
                  <InputNumber min={1} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="retrieval_sparse_limit" label="Sparse limit">
                  <InputNumber min={1} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="retrieval_rerank_top_k" label="Rerank top-k">
                  <InputNumber min={1} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item
                  name="k_values"
                  label="k values"
                  tooltip="Metric cutoffs for recall@k / precision@k / hit@k, e.g. 1,5,10"
                >
                  <Select mode="tags" tokenSeparators={[","]} placeholder="1,5,10" open={false} />
                </Form.Item>
              </Col>
            </Row>
            <Row gutter={16}>
              <Col span={6}>
                <Form.Item name="graph_retrieval_hops" label="Graph hops">
                  <InputNumber min={0} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="graph_retrieval_entity_limit" label="Graph entities">
                  <InputNumber min={1} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
              <Col span={6}>
                <Form.Item name="graph_retrieval_chunk_limit" label="Graph chunks">
                  <InputNumber min={1} style={{ width: "100%" }} placeholder="server" />
                </Form.Item>
              </Col>
            </Row>
          </Form>

          <Flex gap={8} align="center">
            <Button
              type="primary"
              icon={<ThunderboltOutlined />}
              loading={triggering}
              disabled={!suiteId}
              onClick={handleRun}
            >
              Run retrieval eval
            </Button>
            {selected && (
              <Typography.Text type="secondary">
                {selected.case_count} case{selected.case_count === 1 ? "" : "s"} will run
              </Typography.Text>
            )}
          </Flex>
        </Flex>
      </Card>

      <RetrievalEvalRunDrawer
        runId={openRunId}
        open={openRunId !== null}
        onClose={() => setOpenRunId(null)}
      />
    </Flex>
  );
}
