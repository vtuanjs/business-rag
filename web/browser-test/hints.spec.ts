import { test, expect } from "@playwright/test";
import { installApiMocks, installAuthMocks } from "./fixtures/mocks";

test("submits a question and renders hint cards", async ({ page }) => {
  await installApiMocks(page, { hints: { hints: ["Try factoring.", "What are the roots?"] } });
  await page.goto("/");

  await page.getByRole("menuitem", { name: "Hints" }).click();
  await page.getByLabel("Question", { exact: true }).fill("Solve x^2 - 5x + 6 = 0");
  await page.getByRole("button", { name: "Get hints" }).click();

  await expect(page.locator(".card")).toHaveCount(2);
  await expect(page.getByText("Try factoring.")).toBeVisible();
});

test("requires a question before submitting", async ({ page }) => {
  await installApiMocks(page);
  await page.goto("/");

  await page.getByRole("menuitem", { name: "Hints" }).click();
  await page.getByRole("button", { name: "Get hints" }).click();

  await expect(page.getByText("Enter a question")).toBeVisible();
  await expect(page.locator(".card")).toHaveCount(0);
});

test("shows an error alert when the request fails", async ({ page }) => {
  await page.route("**/health", (route) => route.fulfill({ json: { status: "ok", circuits: {} } }));
  await installAuthMocks(page);
  await page.route("**/tutor/chat/threads*", (route) =>
    route.fulfill({ json: { threads: [], has_more: false } })
  );
  await page.route("**/tutor/hints", (route) =>
    route.fulfill({ status: 503, json: { detail: "All providers failed" } })
  );
  await page.goto("/");

  await page.getByRole("menuitem", { name: "Hints" }).click();
  await page.getByLabel("Question", { exact: true }).fill("Solve x^2 - 5x + 6 = 0");
  await page.getByRole("button", { name: "Get hints" }).click();

  await expect(page.getByText("All providers failed")).toBeVisible();
});
