import { test, expect } from "@playwright/test";

const USER = { id: 1, email: "student@example.com", created_at: "2026-01-01T00:00:00Z" };

test("redirects to /login when there is no session", async ({ page }) => {
  await page.route("**/auth/refresh", (route) => route.fulfill({ status: 401, json: { detail: "Missing refresh token" } }));
  await page.goto("/");

  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole("heading", { name: "Study Buddy" })).toBeVisible();
});

test("signs in and lands on the tutor page", async ({ page }) => {
  await page.route("**/auth/refresh", (route) => route.fulfill({ status: 401, json: { detail: "Missing refresh token" } }));
  await page.route("**/auth/login", (route) =>
    route.fulfill({ json: { access_token: "mock-access-token", token_type: "bearer" } })
  );
  await page.route("**/auth/me", (route) => route.fulfill({ json: USER }));
  await page.route("**/health", (route) => route.fulfill({ json: { status: "ok", circuits: {} } }));
  await page.route("**/tutor/chat/threads*", (route) =>
    route.fulfill({ json: { threads: [], has_more: false } })
  );

  await page.goto("/login");
  await page.getByLabel("Email").fill(USER.email);
  await page.getByLabel("Password").fill("hunter2");
  await page.getByRole("button", { name: "Sign in" }).click();

  await expect(page).toHaveURL("/");
  await expect(page.getByText(USER.email)).toBeVisible();
});

test("shows an error alert on invalid credentials", async ({ page }) => {
  await page.route("**/auth/refresh", (route) => route.fulfill({ status: 401, json: { detail: "Missing refresh token" } }));
  await page.route("**/auth/login", (route) =>
    route.fulfill({ status: 401, json: { detail: "Invalid email or password" } })
  );

  await page.goto("/login");
  await page.getByLabel("Email").fill(USER.email);
  await page.getByLabel("Password").fill("wrong");
  await page.getByRole("button", { name: "Sign in" }).click();

  await expect(page.getByText("Invalid email or password")).toBeVisible();
  await expect(page).toHaveURL(/\/login$/);
});

test("sign out returns to the login page", async ({ page }) => {
  await page.route("**/auth/refresh", (route) =>
    route.fulfill({ json: { access_token: "mock-access-token", token_type: "bearer" } })
  );
  await page.route("**/auth/me", (route) => route.fulfill({ json: USER }));
  await page.route("**/auth/logout", (route) => route.fulfill({ status: 204, body: "" }));
  await page.route("**/health", (route) => route.fulfill({ json: { status: "ok", circuits: {} } }));
  await page.route("**/tutor/chat/threads*", (route) =>
    route.fulfill({ json: { threads: [], has_more: false } })
  );

  await page.goto("/");
  await expect(page.getByText(USER.email)).toBeVisible();

  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page).toHaveURL(/\/login$/);
});
