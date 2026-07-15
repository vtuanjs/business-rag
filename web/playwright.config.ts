import { defineConfig, devices } from "@playwright/test";

// UI-only tests: every backend call is mocked (see browser-test/fixtures/mocks.js),
// so these never need the FastAPI app or a real model running.
export default defineConfig({
  testDir: "./browser-test",
  fullyParallel: true,
  reporter: "list",
  use: {
    baseURL: "http://localhost:8000",
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run dev",
    url: "http://localhost:8000",
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
