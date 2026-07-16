import { test, expect } from "@playwright/test";
import { installApiMocks } from "./fixtures/mocks";

// Smoke-tests the RAG chat page: sending a message streams a reply over SSE
// (`POST /chat/stream`), and the thread list (`GET /chat/threads`) reflects
// prior conversations in the sidebar.
test("sends a message and streams a reply", async ({ page }) => {
  await installApiMocks(page, {
    chatStreamEvents: [
      { event: "thread", data: "thread-1" },
      { event: "token", data: "The " },
      { event: "token", data: "policy " },
      { event: "token", data: "says X." },
      { event: "done", data: "{}" },
    ],
  });
  await page.goto("/");

  await page.getByPlaceholder("Ask about your documents…").fill("What does the policy say?");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.getByText("What does the policy say?")).toBeVisible();
  await expect(page.getByText("The policy says X.")).toBeVisible();
});

test("sidebar lists prior conversations and switches between them", async ({ page }) => {
  await installApiMocks(page, {
    threads: [
      { thread_id: "thread-1", title: "Refund policy", created_at: "2026-07-01T00:00:00Z", pinned: false },
      { thread_id: "thread-2", title: "Onboarding steps", created_at: "2026-07-02T00:00:00Z", pinned: false },
    ],
    threadDetails: {
      "thread-1": [{ role: "user", content: "What is the refund policy?" }],
      "thread-2": [{ role: "user", content: "How do I onboard a new hire?" }],
    },
  });
  await page.goto("/");

  await expect(page.getByText("Refund policy")).toBeVisible();
  await expect(page.getByText("Onboarding steps")).toBeVisible();

  await page.getByText("Onboarding steps").click();
  await expect(page.getByText("How do I onboard a new hire?")).toBeVisible();
});

test("starts a new chat from the sidebar", async ({ page }) => {
  await installApiMocks(page, {
    threads: [{ thread_id: "thread-1", title: "Refund policy", created_at: "2026-07-01T00:00:00Z", pinned: false }],
    threadDetails: { "thread-1": [{ role: "user", content: "What is the refund policy?" }] },
  });
  await page.goto("/");

  await page.getByText("Refund policy").click();
  await expect(page.getByText("What is the refund policy?")).toBeVisible();

  await page.getByRole("button", { name: "New chat" }).click();
  await expect(page.getByText("What is the refund policy?")).toHaveCount(0);
});
