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

// A thread that hit its hard length cap (`thread_full` SSE event): the turn is
// refused, a banner with the carry-over summary appears, and "Start new chat"
// clears to a fresh thread with the unsent message restored in the composer.
test("a full thread shows the cap banner and restores the message on new chat", async ({ page }) => {
  await installApiMocks(page, {
    chatStreamEvents: [
      { event: "thread", data: "thread-1" },
      {
        event: "thread_full",
        data: JSON.stringify({
          message: "This conversation has reached its length limit.",
          summary: "You discussed the refund policy and cancellation windows.",
          tokens_used: 21000,
          limit: 20000,
        }),
      },
    ],
  });
  await page.goto("/");

  const input = page.getByPlaceholder("Ask about your documents…");
  await input.fill("One more question");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.getByText("This conversation has reached its length limit.")).toBeVisible();
  // The refused message is not shown as sent, and the composer is closed.
  await expect(page.getByText("One more question")).toHaveCount(0);
  await expect(input).toBeDisabled();
  await expect(page.getByText("Conversation summary")).toBeVisible();

  await page.getByRole("button", { name: "Start new chat" }).click();
  await expect(input).toBeEnabled();
  await expect(input).toHaveValue("One more question");
  await expect(page.getByText("This conversation has reached its length limit.")).toHaveCount(0);
});

// The context-usage ring must survive a refresh / thread switch — it's
// fetched from GET /chat/threads/{id}/context on load, not only set live from
// the `done` event. Denominator is MAX_THREAD_TOKENS.
test("context ring is populated on thread load from the server", async ({ page }) => {
  await installApiMocks(page, {
    threads: [
      { thread_id: "thread-1", title: "Refund policy", created_at: "2026-07-01T00:00:00Z", pinned: false },
    ],
    threadDetails: { "thread-1": [{ role: "user", content: "What is the refund policy?" }] },
    contextUsage: { used: 4391, total: 20000 },
  });
  await page.goto("/");

  await page.getByText("Refund policy").click();
  await expect(page.getByText("What is the refund policy?")).toBeVisible();

  await page.getByRole("button", { name: "Send" }).hover();
  await expect(page.getByText(/Thread usage: 4,391 \/ 20,000 tokens \(22%\)/)).toBeVisible();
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
