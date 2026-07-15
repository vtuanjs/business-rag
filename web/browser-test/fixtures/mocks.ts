// Shared route mocks for the browser tests: every backend endpoint the app
// calls is stubbed here, so specs run against a UI wired to fake data rather
// than a live FastAPI/LLM backend. Import `installApiMocks` and override
// only the pieces a given test cares about.
import type { Page } from "@playwright/test";

interface SseEvent {
  event: string;
  data: string;
}

export function sseBody(events: SseEvent[]): string {
  return events.map(({ event, data }) => `event: ${event}\ndata: ${data}`).join("\n\n") + "\n\n";
}

interface MockThread {
  thread_id: string;
  title: string;
  created_at: string;
  pinned: boolean;
}

interface MockConfig {
  health: { status: string; circuits: Record<string, string> };
  threads: MockThread[];
  threadDetails: Record<string, unknown>;
  chatStreamEvents: SseEvent[];
  hints: { hints: string[] };
  solution: { overview: string; steps: string[]; final_answer: string };
  user: { id: number; email: string; type: "USER" | "ADMIN"; created_at: string };
}

const DEFAULTS: MockConfig = {
  health: { status: "ok", circuits: {} },
  threads: [],
  threadDetails: {},
  chatStreamEvents: [
    { event: "thread", data: "mock-thread" },
    { event: "token", data: "Mocked reply." },
    { event: "done", data: "" },
  ],
  hints: { hints: ["Mock hint."] },
  solution: { overview: "Mock overview.", steps: ["Mock step."], final_answer: "Mock answer." },
  user: {
    id: 1,
    email: "student@example.com",
    type: "USER",
    created_at: "2026-01-01T00:00:00Z",
  },
};

const MOCK_ACCESS_TOKEN = "mock-access-token";

// The app calls /auth/refresh + /auth/me on boot to establish a session —
// mocking those two here is what makes every spec below land on the
// authenticated tutor page without driving the login form. auth.spec.ts
// covers the login form itself with its own routes.
export async function installAuthMocks(page: Page, config: MockConfig = DEFAULTS) {
  await page.route("**/auth/refresh", (route) =>
    route.fulfill({ json: { access_token: MOCK_ACCESS_TOKEN, token_type: "bearer" } })
  );
  await page.route("**/auth/me", (route) => route.fulfill({ json: config.user }));
  await page.route("**/auth/logout", (route) => route.fulfill({ status: 204, body: "" }));
}

export async function installApiMocks(page: Page, overrides: Partial<MockConfig> = {}) {
  const config: MockConfig = { ...DEFAULTS, ...overrides };

  await page.route("**/health", (route) => route.fulfill({ json: config.health }));
  await installAuthMocks(page, config);

  // Mutable so a spec can pin/unpin/rename/delete and see GET
  // /tutor/chat/threads reflect it — mirrors the backend's pinned-first
  // ordering (see ChatThreadStore.list_owners_for_user) closely enough for
  // a UI test.
  const pinnedIds = new Set(config.threads.filter((t) => t.pinned).map((t) => t.thread_id));
  const titleOverrides = new Map<string, string>();
  const deletedIds = new Set<string>();

  await page.route("**/tutor/**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    if (pathname === "/tutor/chat/threads" && request.method() === "GET") {
      const threads = config.threads
        .filter((t) => !deletedIds.has(t.thread_id))
        .map((t) => ({
          ...t,
          pinned: pinnedIds.has(t.thread_id),
          title: titleOverrides.get(t.thread_id) ?? t.title,
        }))
        .sort((a, b) => Number(b.pinned) - Number(a.pinned));
      return route.fulfill({ json: { threads, has_more: false } });
    }

    const pinMatch = pathname.match(/^\/tutor\/chat\/threads\/([^/]+)\/pin$/);
    if (pinMatch && (request.method() === "POST" || request.method() === "DELETE")) {
      if (request.method() === "POST") pinnedIds.add(pinMatch[1]);
      else pinnedIds.delete(pinMatch[1]);
      return route.fulfill({ status: 204, body: "" });
    }

    const threadMatch = pathname.match(/^\/tutor\/chat\/threads\/([^/]+)$/);
    if (threadMatch && request.method() === "GET") {
      const messages = config.threadDetails[decodeURIComponent(threadMatch[1])];
      if (!messages) return route.fulfill({ status: 404, json: { detail: "Thread not found" } });
      return route.fulfill({
        json: { thread_id: threadMatch[1], messages, has_more: false, next_before: null },
      });
    }

    if (threadMatch && request.method() === "PATCH") {
      const { title } = request.postDataJSON() as { title: string };
      titleOverrides.set(decodeURIComponent(threadMatch[1]), title);
      return route.fulfill({ status: 204, body: "" });
    }

    if (threadMatch && request.method() === "DELETE") {
      deletedIds.add(decodeURIComponent(threadMatch[1]));
      return route.fulfill({ status: 204, body: "" });
    }

    if (pathname === "/tutor/chat/stream" && request.method() === "POST") {
      return route.fulfill({
        contentType: "text/event-stream",
        body: sseBody(config.chatStreamEvents),
      });
    }

    if (pathname === "/tutor/hints" && request.method() === "POST") {
      return route.fulfill({ json: config.hints });
    }

    if (pathname === "/tutor/solution" && request.method() === "POST") {
      return route.fulfill({ json: config.solution });
    }

    return route.continue();
  });
}

export interface MockEscalation {
  id: string;
  tool_domain: string;
  source: string;
  name: string | null;
  status: string;
  question: string;
  created_at: string;
  promoted_at: string | null;
  model_chain: string[];
  thinking_budget_tokens: number;
  reply_schema: string;
  reply_payload: Record<string, unknown>;
  thread_id: string | null;
  user_id: number | null;
  request_id: string | null;
}

export function mockEscalation(overrides: Partial<MockEscalation> = {}): MockEscalation {
  return {
    id: "esc-1",
    tool_domain: "escalation",
    source: "ai_tutor",
    name: null,
    status: "NEW",
    question: "integrate x^2 * sin(x) dx",
    created_at: "2026-07-06T12:00:00Z",
    promoted_at: null,
    model_chain: ["ollama:qwen3:4b"],
    thinking_budget_tokens: 1024,
    reply_schema: "EscalationOutput",
    reply_payload: { steps: ["integrate by parts"], final_answer: "the answer" },
    thread_id: null,
    user_id: null,
    request_id: null,
    ...overrides,
  };
}

// Stubs the /admin escalation API for the admin spec. `escalations` is a
// mutable list so a PATCH updates it and the follow-up GET reflects the change.
export async function installAdminMocks(page: Page, escalations: MockEscalation[]) {
  const rows = [...escalations];

  await page.route("**/admin/escalations**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    const detailMatch = pathname.match(/^\/admin\/escalations\/([^/]+)$/);
    if (detailMatch) {
      const id = decodeURIComponent(detailMatch[1]);
      const idx = rows.findIndex((r) => r.id === id);
      if (idx === -1) return route.fulfill({ status: 404, json: { detail: "not found" } });
      if (request.method() === "PATCH") {
        const patch = request.postDataJSON() as { name?: string | null; status?: string | null };
        if (patch.name !== undefined && patch.name !== null) rows[idx].name = patch.name;
        if (patch.status) rows[idx].status = patch.status;
      }
      return route.fulfill({ json: rows[idx] });
    }

    // The glob also catches Vite's own source modules under
    // /src/app/admin/escalations/* — pass those through to the dev server
    // instead of answering them with JSON (same route.continue() escape
    // hatch installApiMocks uses for /src/app/tutor/*).
    if (!pathname.startsWith("/admin/escalations")) return route.continue();

    // List: strip the detail-only fields down to the summary shape.
    const items = rows.map((r) => ({
      id: r.id,
      tool_domain: r.tool_domain,
      source: r.source,
      name: r.name,
      status: r.status,
      question: r.question,
      created_at: r.created_at,
      promoted_at: r.promoted_at,
    }));
    return route.fulfill({ json: { items, has_more: false } });
  });
}

export interface MockSpan {
  id: string;
  session_id: string;
  parent_id: string | null;
  name: string;
  kind: string;
  model_id: string | null;
  provider: string | null;
  outcome: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  ttft_ms: number | null;
  duration_ms: number | null;
  error: string | null;
  attributes: Record<string, unknown>;
  started_at: string;
}

export function mockSpan(overrides: Partial<MockSpan> = {}): MockSpan {
  return {
    id: "span-1",
    session_id: "sess-1",
    parent_id: null,
    name: "chat_reply",
    kind: "FLOW_METHOD",
    model_id: null,
    provider: null,
    outcome: "success",
    input_tokens: null,
    output_tokens: null,
    cost_usd: null,
    ttft_ms: null,
    duration_ms: 120,
    error: null,
    attributes: {},
    started_at: "2026-07-06T12:00:00Z",
    ...overrides,
  };
}

// Stubs GET /admin/spans for the Tracing tab — the default /admin landing
// page (AdminLayout's index route redirects there), so every admin.spec.ts
// test that reaches /admin at all needs this mocked or the tab's fetch falls
// through to real network.
export async function installSpanMocks(page: Page, spans: MockSpan[] = []) {
  await page.route("**/admin/spans**", (route) =>
    route.fulfill({ json: { items: spans, has_more: false } })
  );
}

export interface MockSession {
  id: string;
  kind: "CHAT" | "HINT" | "SOLUTION" | "EVAL";
  user_id: number | null;
  thread_id: string | null;
  request_id: string | null;
  eval_run_id: string | null;
  total_cost_usd: number | null;
  total_tokens: number | null;
  span_count: number;
  started_at: string;
  ended_at: string | null;
  spans?: unknown[];
  scores?: unknown[];
}

export function mockSession(overrides: Partial<MockSession> = {}): MockSession {
  return {
    id: "sess-1",
    kind: "CHAT",
    user_id: 1,
    thread_id: "thread-1",
    request_id: "req-1",
    eval_run_id: null,
    total_cost_usd: 0.002,
    total_tokens: 150,
    span_count: 2,
    started_at: "2026-07-06T12:00:00Z",
    ended_at: "2026-07-06T12:00:05Z",
    spans: [],
    scores: [],
    ...overrides,
  };
}

// Stubs the /admin/sessions API for the Sessions tab / session detail page.
export async function installSessionMocks(page: Page, sessions: MockSession[]) {
  await page.route("**/admin/sessions**", async (route) => {
    const { pathname } = new URL(route.request().url());
    if (!pathname.startsWith("/admin/sessions")) return route.continue();

    const detailMatch = pathname.match(/^\/admin\/sessions\/([^/]+)$/);
    if (detailMatch) {
      const id = decodeURIComponent(detailMatch[1]);
      const row = sessions.find((s) => s.id === id);
      if (!row) return route.fulfill({ status: 404, json: { detail: "not found" } });
      return route.fulfill({ json: { ...row, spans: row.spans ?? [], scores: row.scores ?? [] } });
    }

    const items = sessions.map(({ spans: _spans, scores: _scores, ...summary }) => summary);
    return route.fulfill({ json: { items, has_more: false } });
  });
}

export interface MockEvalCaseStatus {
  id: string;
  case_id: string;
  task: string;
  question: string;
  expected_tool: string | null;
  criteria: string[];
  status: "NEVER_RUN" | "PASSED" | "FAILED" | "RUNNING";
  last_run_id: string | null;
  last_run_started_at: string | null;
  last_passed: boolean | null;
  last_model: string | null;
}

export function mockEvalCaseStatus(overrides: Partial<MockEvalCaseStatus> = {}): MockEvalCaseStatus {
  return {
    id: "case-1",
    case_id: "case-1",
    task: "hint",
    question: "What is 2 + 2?",
    expected_tool: null,
    criteria: ["correctness"],
    status: "NEVER_RUN",
    last_run_id: null,
    last_run_started_at: null,
    last_passed: null,
    last_model: null,
    ...overrides,
  };
}

// Stubs the /admin/evals API for the Evaluate tab — suites, models, an
// in-memory run list that a triggered POST appends to (mirrors
// installAdminMocks' mutable-array pattern for escalations), and the
// test-case-first status list a suite shows (GET .../case-statuses).
// Triggering a run flips the matched cases (by `case_ids`, or every case
// when unset) to RUNNING, same as a real run would eventually reflect once
// its first task starts — lets a spec assert on the visible status change
// after clicking "Run" without needing a live Celery worker.
export async function installEvalMocks(
  page: Page,
  config: {
    suites?: unknown[];
    models?: string[];
    runs?: unknown[];
    cases?: MockEvalCaseStatus[];
  } = {}
) {
  const suites = config.suites ?? [];
  const models = config.models ?? ["openrouter:openai/gpt-4o"];
  const runs = [...(config.runs ?? [])];
  const cases = [...(config.cases ?? [])];

  await page.route("**/admin/evals/suites**", async (route) => {
    const { pathname } = new URL(route.request().url());
    const casesMatch = pathname.match(/^\/admin\/evals\/suites\/([^/]+)\/cases$/);
    if (casesMatch) return route.fulfill({ json: [] });
    const statusesMatch = pathname.match(/^\/admin\/evals\/suites\/([^/]+)\/case-statuses$/);
    if (statusesMatch) return route.fulfill({ json: { items: cases, has_more: false } });
    return route.fulfill({ json: suites });
  });

  await page.route("**/admin/evals/models", (route) => route.fulfill({ json: { models } }));

  await page.route("**/admin/evals/runs**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    const detailMatch = pathname.match(/^\/admin\/evals\/runs\/([^/]+)$/);
    if (detailMatch) {
      const id = decodeURIComponent(detailMatch[1]);
      const run = runs.find((r: any) => r.id === id);
      if (!run) return route.fulfill({ status: 404, json: { detail: "not found" } });
      return route.fulfill({ json: { ...run, results: run.results ?? [] } });
    }

    if (request.method() === "POST") {
      const body = request.postDataJSON();
      const newRun = {
        id: `run-${runs.length + 1}`,
        suite_id: body.suite_id,
        triggered_by: 1,
        model: body.model ?? null,
        judge_model: body.judge_model ?? null,
        status: "RUNNING",
        passed_count: null,
        total_count: null,
        criterion_means: {},
        started_at: new Date().toISOString(),
        ended_at: null,
        results: [],
      };
      runs.unshift(newRun);
      const affected: Set<string> | null = body.case_ids ? new Set(body.case_ids) : null;
      for (const c of cases) {
        if (!affected || affected.has(c.case_id)) {
          c.status = "RUNNING";
          c.last_run_id = newRun.id;
          c.last_run_started_at = newRun.started_at;
        }
      }
      return route.fulfill({ status: 202, json: newRun });
    }

    const items = runs.map(({ results: _results, ...summary }: any) => summary);
    return route.fulfill({ json: { items, has_more: false } });
  });
}
