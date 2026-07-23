import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: false,
  reporter: "list",
  timeout: 60000,
  use: {
    baseURL: "http://127.0.0.1:8094",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: "python -m uvicorn app.main:app --host 127.0.0.1 --port 8094",
    url: "http://127.0.0.1:8094/api/health",
    reuseExistingServer: true,
    timeout: 120000,
  },
});
