import { test, expect } from "@playwright/test";
import {
  installApiMocks,
  installAdminMocks,
  installEvalMocks,
  installSessionMocks,
  installSpanMocks,
  mockEscalation,
  mockEvalCaseStatus,
  mockSession,
} from "./fixtures/mocks";

const ADMIN_USER = {
  id: 1,
  email: "admin@example.com",
  type: "ADMIN" as const,
  created_at: "2026-01-01T00:00:00Z",
};

test("admin sees the Admin nav, lists escalations, and edits one", async ({ page }) => {
  await installApiMocks(page, { user: ADMIN_USER });
  await installSpanMocks(page);
  await installAdminMocks(page, [
    mockEscalation({ id: "esc-1", question: "integrate x^2 * sin(x) dx", status: "NEW" }),
  ]);
  await page.goto("/");

  await page.getByRole("button", { name: "Admin" }).click();
  // AdminLayout's index route redirects to Tracing (the default tab).
  await expect(page).toHaveURL(/\/admin\/tracing$/);

  await page.getByRole("menuitem", { name: "Escalations" }).click();
  await expect(page).toHaveURL(/\/admin\/escalations$/);
  await expect(page.getByText("integrate x^2 * sin(x) dx")).toBeVisible();

  await page.getByText("integrate x^2 * sin(x) dx").click();
  await expect(page).toHaveURL(/\/admin\/escalations\/esc-1$/);
  await expect(page.getByText("integrate by parts")).toBeVisible();

  await page.getByLabel("Name (unique label)").fill("integration-by-parts");
  // AntD Select's clickable area is the selector container, not its 0-size
  // search input; the detail form has exactly one Select.
  await page.locator(".ant-select-selector").click();
  await page.getByTitle("In progress").click();
  await page.getByRole("button", { name: "Save" }).click();

  // The mock persists the PATCH; go back to the list and confirm the new status.
  await page.getByRole("button", { name: "Back to list" }).click();
  await expect(page.getByText("IN_PROGRESS")).toBeVisible();
});

test("admin browses sessions and triggers an eval run", async ({ page }) => {
  await installApiMocks(page, { user: ADMIN_USER });
  await installSpanMocks(page);
  await installAdminMocks(page, []);
  await installSessionMocks(page, [
    mockSession({ id: "sess-1", kind: "CHAT", thread_id: "thread-1" }),
  ]);
  await installEvalMocks(page, {
    suites: [
      {
        id: "suite-1",
        name: "golden-set",
        description: null,
        content_hash: "h1",
        synced_at: "2026-07-06T12:00:00Z",
      },
    ],
    models: ["openrouter:openai/gpt-4o"],
    cases: [mockEvalCaseStatus({ case_id: "case-1", question: "What is 2 + 2?" })],
  });
  await page.goto("/admin");

  await page.getByRole("menuitem", { name: "Sessions" }).click();
  await expect(page).toHaveURL(/\/admin\/sessions$/);
  await expect(page.getByText("thread-1")).toBeVisible();
  await page.getByText("thread-1").click();
  // Sessions are grouped by thread (a TraceSession is one turn, not a whole
  // conversation) — the detail route is keyed on thread id, not session id.
  await expect(page).toHaveURL(/\/admin\/sessions\/thread-1$/);
  await expect(page.getByRole("heading", { name: "Session" })).toBeVisible();
  await page.getByRole("button", { name: "Back to list" }).click();

  await page.getByRole("menuitem", { name: "Evaluations" }).click();
  await expect(page).toHaveURL(/\/admin\/evaluate$/);
  // The one synced suite auto-selects once loaded, so the case list and
  // "Run all" button are ready without picking anything from a dropdown.
  await expect(page.getByText("What is 2 + 2?")).toBeVisible();
  await page.getByRole("button", { name: "Run all" }).click();
  // The mock flips the matched case to RUNNING once the run is triggered —
  // same status the case-statuses list would show once a real run's first
  // task starts — rendered via its display label, not the raw enum value.
  await expect(page.getByText("In progress")).toBeVisible();
});

test("a non-admin user cannot reach /admin", async ({ page }) => {
  await installApiMocks(page); // default user.type === "USER"
  await page.goto("/admin");

  // RequireAdmin redirects back to the tutor; the Admin nav is never rendered.
  await expect(page.getByRole("menuitem", { name: "Chat" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Admin" })).toHaveCount(0);
});
