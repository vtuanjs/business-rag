import { test, expect } from "@playwright/test";
import { installApiMocks } from "./fixtures/mocks";

test("submits a question and renders overview, steps, and final answer", async ({ page }) => {
  await installApiMocks(page, {
    solution: {
      overview: "Isolate x by eliminating the fraction.",
      steps: ["Multiply both sides by x.", "Solve the resulting quadratic."],
      final_answer: "$x = \\frac{-5 \\pm \\sqrt{145}}{4}$",
    },
  });
  await page.goto("/");

  await page.getByRole("menuitem", { name: "Solution" }).click();
  await page.getByLabel("Question", { exact: true }).fill("Solve 2x + 5 = 15/x");
  await page.getByRole("button", { name: "Get worked solution" }).click();

  await expect(page.getByText("Approach")).toBeVisible();
  await expect(page.getByText("Isolate x by eliminating the fraction.")).toBeVisible();
  await expect(page.getByText("Step 1")).toBeVisible();
  await expect(page.getByText("Step 2")).toBeVisible();
  await expect(page.locator(".card.answer .katex")).toBeVisible();
});

test("renders a final answer even when the model omits math delimiters", async ({ page }) => {
  await installApiMocks(page, {
    solution: {
      overview: "Factor the quadratic.",
      steps: ["Factor: (x - 2)(x - 3) = 0."],
      final_answer: "x = 2 \\text{ or } x = 3",
    },
  });
  await page.goto("/");

  await page.getByRole("menuitem", { name: "Solution" }).click();
  await page.getByLabel("Question", { exact: true }).fill("Solve x^2 - 5x + 6 = 0");
  await page.getByRole("button", { name: "Get worked solution" }).click();

  await expect(page.locator(".card.answer .katex")).toBeVisible();
  // KaTeX keeps a hidden MathML annotation carrying the raw LaTeX source, so
  // assert against the visible HTML rendering only, not the whole card text.
  await expect(page.locator(".card.answer .katex-html")).not.toContainText("\\text");
});
