import { test, expect } from "@playwright/test";
import {
  installApiMocks,
  installDocumentMocks,
  installEvalMocks,
  mockEvalCaseStatus,
} from "./fixtures/mocks";

const ADMIN_USER = {
  id: 1,
  email: "admin@example.com",
  type: "ADMIN" as const,
  created_at: "2026-01-01T00:00:00Z",
};

test("admin sees the Admin nav and uploads a document", async ({ page }) => {
  await installApiMocks(page, { user: ADMIN_USER });
  await installDocumentMocks(page, { title: "Employee handbook", status: "PENDING" });
  await page.goto("/");

  await page.getByRole("button", { name: "Admin" }).click();
  // AdminLayout's index route redirects to Dashboard (the default tab).
  await expect(page).toHaveURL(/\/admin\/dashboard$/);

  // "Documents" lives inside the collapsible "Knowledge base" SubMenu —
  // open it before the child item is clickable.
  await page.getByText("Knowledge base").click();
  await page.getByRole("menuitem", { name: "Documents" }).click();
  await expect(page).toHaveURL(/\/admin\/documents$/);

  await page.getByPlaceholder("Title (optional)").fill("Employee handbook");
  await page.setInputFiles('input[type="file"]', {
    name: "handbook.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("mock pdf bytes"),
  });
  await page.getByRole("button", { name: "Upload & ingest" }).click();

  await expect(page.getByRole("cell", { name: "Employee handbook" })).toBeVisible();
  await expect(page.getByText("PENDING")).toBeVisible();
});

test("admin triggers an eval run", async ({ page }) => {
  await installApiMocks(page, { user: ADMIN_USER });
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

  // "Evaluations" lives inside the collapsible "Evaluation" SubMenu — open it
  // before its child item is clickable.
  await page.getByText("Evaluation", { exact: true }).click();
  await page.getByRole("menuitem", { name: "Evaluations" }).click();
  await expect(page).toHaveURL(/\/admin\/evaluate/);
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

  // RequireAdmin redirects back to the chat page; the Admin nav is never rendered.
  await expect(page.getByRole("button", { name: "New chat" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Admin" })).toHaveCount(0);
});
