import { defineConfig } from "@playwright/test";

const origin = "http://127.0.0.1:4188";

export default defineConfig({
  testDir: "tests/browser",
  timeout: 70_000,
  workers: 2,
  reporter: [["list"], ["json", { outputFile: "test-results/browser.json" }]],
  use: {
    baseURL: origin,
    channel: "chrome",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: "npm run build && python3 -m http.server 4188 --bind 127.0.0.1 --directory dist",
    url: origin,
    reuseExistingServer: false,
  },
});
