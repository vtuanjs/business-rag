// Wire-shape types mirroring the FastAPI Pydantic schemas this client talks
// to (src/auth/schemas.py, src/api/schemas.py) — kept here rather than
// colocated with each hook since several features share them.

export type UserType = "USER" | "ADMIN";

export interface User {
  id: number;
  email: string;
  type: UserType;
  created_at: string;
}

export type AuthStatus = "loading" | "authenticated" | "unauthenticated";

export interface AuthState {
  status: AuthStatus;
  user: User | null;
}

export type MessageRole = "user" | "assistant" | "error";

export interface ChatMessage {
  role: MessageRole;
  content: string;
}

export interface ChatThreadSummary {
  thread_id: string;
  title: string;
  created_at: string;
  pinned: boolean;
}

export interface ChatThreadPage {
  threads: ChatThreadSummary[];
  has_more: boolean;
}

export interface ChatThreadDetail {
  thread_id: string;
  messages: ChatMessage[];
  has_more: boolean;
  next_before: number | null;
}

export type CircuitState = Record<string, string>;

// Document ingestion types — mirror api.schemas' DocumentRequest/
// DocumentResponse/IngestionJobResponse/DocumentPage. `POST /documents`
// registers an already-uploaded `/files/<key>` path (from `POST /files`) for
// ingestion and returns the Document row synchronously (status starts
// PENDING, plus `latest_job_id` for polling `GET /ingestion-jobs/{id}`);
// `GET /documents` lists every document (see
// app/admin/_logic/useDocumentUpload.ts).
// A document is a container of one or more files (sub-documents). `POST
// /documents` takes a list of `/files/<key>` paths; a file can be added/
// removed from an existing document via the `/documents/{id}/files` routes.
export interface DocumentRequest {
  source_uris: string[];
  title?: string | null;
  collection_id?: string | null;
}

export type DocumentStatus = string;

export interface DocumentResponse {
  id: string;
  collection_id: string | null;
  source_uri: string | null;
  title: string | null;
  mime: string | null;
  status: DocumentStatus;
  page_count: number | null;
  file_count: number;
  created_at: string;
  updated_at: string;
  latest_job_id: string | null;
}

export interface DocumentPage {
  items: DocumentResponse[];
  has_more: boolean;
  total: number;
}

// One file (sub-document) within a document container — mirrors
// api.schemas' DocumentFileResponse.
export interface DocumentFileResponse {
  id: string;
  document_id: string;
  source_uri: string;
  title: string | null;
  filename: string | null;
  mime: string | null;
  status: DocumentStatus;
  page_count: number | null;
  valid_from: string | null;
  superseded_by_id: string | null;
  created_at: string;
  updated_at: string;
  latest_job_id: string | null;
}

export interface DocumentFileListResponse {
  items: DocumentFileResponse[];
}

// api.schemas' ChunkResponse — the read-only chunk inspector
// (`GET /admin/documents/{id}/chunks`). `context_header` is what gets
// embedded and full-text indexed; `text` alone is what the model is shown.
export interface ChunkResponse {
  id: string;
  document_id: string;
  document_file_id: string | null;
  ordinal: number;
  text: string;
  context_header: string | null;
  page_no: number | null;
  section_path: string | null;
  figure_key: string | null;
  embedding_present: boolean;
  created_at: string;
}

export interface ChunkPage {
  items: ChunkResponse[];
  total: number;
}

// Knowledge graph types — mirror api.schemas' GraphNode/GraphEdge/
// KnowledgeGraphResponse. Document-scoped entities/relations extracted at
// ingestion time (ingestion.entities), visualization-only today.
export interface GraphNode {
  id: string;
  label: string;
  type: string;
  description: string | null;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  description: string | null;
}

export interface KnowledgeGraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

// Entity maintenance — mirror api.schemas' EntityResponse/EntityAliasResponse/
// CreateEntityAliasResponse. A description edit (PATCH /admin/entities/{id})
// is immediate but wiped by the next re-ingestion of its document; an alias
// (POST /admin/entity-aliases) is durable — it renames every matching entity
// across every document now and is consulted by every future ingestion run.
export interface EntityResponse {
  id: string;
  document_id: string;
  name: string;
  type: string;
  description: string | null;
}

// GET /admin/entities/search — corpus-wide, case-insensitive (full-text,
// prefix-per-token) entity search, for finding a merge target that isn't in
// the document currently open in the knowledge-graph view.
export interface EntitySearchResponse {
  items: EntityResponse[];
}

export interface EntityAliasResponse {
  id: string;
  alias_name: string;
  alias_type: string;
  canonical_name: string;
  canonical_type: string;
  created_at: string;
}

export interface CreateEntityAliasResponse {
  alias: EntityAliasResponse;
  entities_renamed: number;
  // Rows removed because a rename landed two entities in the same document
  // under the same name/type — the actual node-hiding step, distinct from
  // entities_renamed (which can rename a row without removing any node).
  entities_merged: number;
}


// Admin dashboard types — mirror api.schemas'
// DailyStatPoint/DashboardModelStat/DashboardStatsResponse.
export type DashboardRange = "1d" | "7d" | "30d";

export interface DailyStatPoint {
  date: string;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cost_usd: number;
  total_threads_created: number;
  total_sessions_created: number;
}

export interface DashboardModelStat {
  id: string;
  provider: string | null;
  model: string;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  success_calls: number;
  error_calls: number;
}

export interface DashboardStatsResponse {
  range_days: number;
  days: DailyStatPoint[];
  totals: DailyStatPoint;
  models: DashboardModelStat[];
}

// Admin evals types — mirror api.schemas'
// EvalSuiteSummary/EvalCaseSummary/EvalModelsResponse/TriggerEvalRunRequest/
// EvalRunSummary/EvalCaseResultSummary/EvalRunDetail/EvalRunPage.
export interface EvalSuiteSummary {
  id: string;
  name: string;
  description: string | null;
  content_hash: string;
  synced_at: string;
}

// Mirrors evals.runner.CaseType — LLM_EVAL if any of a case's
// criteria is judge-scored, CODE_EVAL only if every criterion is a
// deterministic code check.
export type EvalCaseType = "LLM_EVAL" | "CODE_EVAL";

export interface EvalCaseSummary {
  id: string;
  case_id: string;
  task: string;
  question: string;
  expected_answer: string | null;
  expected_tool: string | null;
  expected_tool_domain: string | null;
  criteria: string[];
  case_type: EvalCaseType;
}

export interface EvalModelsResponse {
  models: string[];
}

// Mirrors api.schemas.CriterionInfo — GET /admin/evals/criteria.
// Static metadata for every evals.runner.Criterion: what it checks, whether
// it's code-checked or judge-scored, and its check_thresholds minimum.
export interface CriterionInfo {
  name: string;
  case_type: EvalCaseType;
  description: string | null;
  threshold: number | null;
}

// Mirrors api.schemas.DatasetImportResponse — POST /admin/datasets/import.
export interface DatasetImportResponse {
  suite: EvalSuiteSummary;
  imported_count: number;
}

export type DatasetFormat = "yaml" | "csv" | "json";

// Admin prompts types (read-only) — mirror api.schemas'
// PromptSummary/PromptDetail. data/prompts/*.yaml stays the runtime source
// of truth (ADR 0009); this is a browsable mirror only.
export interface PromptSummary {
  id: string;
  name: string;
  description: string;
  content_hash: string;
  synced_at: string;
}

export interface PromptDetail extends PromptSummary {
  prompt: string;
}

export interface PromptVersionSummary {
  id: string;
  description: string;
  prompt: string;
  content_hash: string;
  synced_at: string;
  archived_at: string;
}

// Admin tool-catalog types (read-only) — mirror api.schemas'
// ToolExemplarSummary/ToolSummary/ToolDetail/ToolPage/ToolDomainSummary/
// ToolDomainDetail. `just sync-tools` stays the runtime source of truth.
export interface ToolExemplarSummary {
  id: string;
  exemplar_text: string;
}

export interface ToolSummary {
  id: number;
  name: string;
  domain_id: string;
  description: string;
  content_hash: string;
  created_at: string;
  updated_at: string;
}

export interface ToolDetail extends ToolSummary {
  tool_schema: Record<string, unknown>;
  tool_metadata: Record<string, unknown>;
  exemplars: ToolExemplarSummary[];
}

export interface ToolPage {
  items: ToolSummary[];
  has_more: boolean;
  total: number;
}

export interface ToolDomainSummary {
  id: string;
  description: string;
  catalog_hash: string;
  created_at: string;
  updated_at: string;
}

export interface ToolDomainDetail extends ToolDomainSummary {
  exemplars: ToolExemplarSummary[];
}

export interface TriggerEvalRunRequest {
  suite_id: string;
  model?: string | null;
  judge_model?: string | null;
  case_ids?: string[] | null;
}

export type EvalRunStatus = "RUNNING" | "DONE" | "ERROR";

export interface EvalRunSummary {
  id: string;
  suite_id: string;
  suite_name: string | null;
  triggered_by: number | null;
  model: string | null;
  judge_model: string | null;
  case_ids: string[] | null;
  status: EvalRunStatus;
  passed_count: number | null;
  total_count: number | null;
  criterion_means: Record<string, number>;
  started_at: string;
  ended_at: string | null;
}

export interface EvalCaseResultSummary {
  id: string;
  run_id: string;
  case_id: string;
  session_id: string | null;
  passed: boolean | null;
  scores: Record<string, number>;
  provider: string | null;
  model: string | null;
  duration_ms: number | null;
  notes: string | null;
}

export interface EvalRunDetail extends EvalRunSummary {
  results: EvalCaseResultSummary[];
}

export interface EvalRunPage {
  items: EvalRunSummary[];
  has_more: boolean;
  total: number;
}

// Retrieval evals (ADR 0018) — mirror api.schemas' RetrievalEval* models. A
// retrieval run scores the real dense+sparse+graph+rerank pipeline against a
// labelled query->relevant-chunk set, so it carries a *config snapshot* (the
// A/B knob) instead of a model choice.
export interface RetrievalEvalSuiteSummary {
  id: string;
  name: string;
  description: string | null;
  case_count: number;
  synced_at: string;
}

export interface RetrievalEvalCaseSummary {
  id: string;
  case_id: string;
  query: string;
  relevant_chunk_ids: string[];
}

export interface RetrievalDatasetImportResponse {
  suite: RetrievalEvalSuiteSummary;
  imported_count: number;
}

// Every field optional — omitted means "use the live server setting".
export interface RetrievalRunConfig {
  graph_retrieval_enabled?: boolean | null;
  query_expansion_enabled?: boolean | null;
  hyde_enabled?: boolean | null;
  query_expansion_max_queries?: number | null;
  retrieval_dense_limit?: number | null;
  retrieval_sparse_limit?: number | null;
  retrieval_rerank_top_k?: number | null;
  graph_retrieval_entity_limit?: number | null;
  graph_retrieval_hops?: number | null;
  graph_retrieval_chunk_limit?: number | null;
}

export interface TriggerRetrievalEvalRunRequest {
  suite_id: string;
  case_ids?: string[] | null;
  config?: RetrievalRunConfig;
  k_values?: number[] | null;
}

export interface RetrievalEvalRunSummary {
  id: string;
  suite_id: string;
  suite_name: string | null;
  triggered_by: number | null;
  case_ids: string[] | null;
  status: EvalRunStatus;
  config: RetrievalRunConfig;
  k_values: number[];
  aggregate: Record<string, number>;
  scored_count: number | null;
  skipped_count: number | null;
  total_count: number | null;
  started_at: string;
  ended_at: string | null;
}

export interface RetrievalEvalCaseResultSummary {
  id: string;
  run_id: string;
  case_id: string;
  query: string;
  retrieved: string[];
  metrics: Record<string, number>;
  notes: string | null;
}

export interface RetrievalEvalRunDetail extends RetrievalEvalRunSummary {
  results: RetrievalEvalCaseResultSummary[];
}

export interface RetrievalEvalRunPage {
  items: RetrievalEvalRunSummary[];
  has_more: boolean;
  total: number;
}

// Test-case-first Evaluate view — mirror api.schemas'
// EvalCaseStatusSummary/EvalCaseStatusPage/EvalCaseHistoryEntry/EvalCaseHistoryResponse.
export type EvalCaseStatusValue = "NEVER_RUN" | "PASSED" | "FAILED" | "RUNNING";

export interface EvalCaseStatusSummary {
  id: string;
  case_id: string;
  task: string;
  question: string;
  expected_tool: string | null;
  criteria: string[];
  case_type: EvalCaseType;
  status: EvalCaseStatusValue;
  last_run_id: string | null;
  last_run_started_at: string | null;
  last_passed: boolean | null;
  last_model: string | null;
}

export interface EvalCaseStatusPage {
  items: EvalCaseStatusSummary[];
  has_more: boolean;
  total: number;
}

export interface EvalCaseHistoryEntry {
  run_id: string;
  run_status: EvalRunStatus;
  model: string | null;
  judge_model: string | null;
  started_at: string;
  ended_at: string | null;
  passed: boolean | null;
  scores: Record<string, number>;
  duration_ms: number | null;
  notes: string | null;
  session_id: string | null;
}

export interface EvalCaseHistoryResponse {
  case_id: string;
  entries: EvalCaseHistoryEntry[];
}

// Admin AI Gateway panel types — mirror api.schemas'
// CircuitBreakerSummary/CircuitBreakerListResponse/KVCacheEntrySummary/
// KVCachePage/SemanticCacheEntrySummary/SemanticCacheEntryDetail/
// SemanticCacheEntryPage.
export interface CircuitBreakerSummary {
  model_id: string;
  state: string;
  failure_count: number;
  window_calls: number;
  failure_rate: number;
  opened_at: string | null;
  recovery_seconds: number;
  retry_after_seconds: number | null;
}

export interface CircuitBreakerListResponse {
  items: CircuitBreakerSummary[];
}

export interface KVCacheEntrySummary {
  key: string;
  value_preview: string;
  ttl_seconds: number | null;
}

export interface KVCachePage {
  items: KVCacheEntrySummary[];
  next_cursor: number;
}

export interface SemanticCacheEntrySummary {
  id: string;
  namespace: string;
  question: string | null;
  source_ref: string | null;
  created_at: string;
  payload_preview: string;
}

export interface SemanticCacheEntryDetail extends SemanticCacheEntrySummary {
  payload: Record<string, unknown>;
}

export interface SemanticCacheEntryPage {
  items: SemanticCacheEntrySummary[];
  has_more: boolean;
  total: number;
}
