import { defineConfig, devices } from "@playwright/test";

// The read-only demo (D-086): build it first with `VITE_DEMO=1 npm run build`. Served by
// `vite preview` under /DatasetDNA/, as GitHub Pages serves it. No network, no Python.
export default defineConfig({
  testDir: "e2e-demo",
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: "list",
  use: { baseURL: "http://127.0.0.1:4174/DatasetDNA/", trace: "off", ...devices["Desktop Chrome"] },
  webServer: {
    command: "npx vite preview --port 4174 --strictPort --host 127.0.0.1",
    env: { VITE_DEMO: "1" },
    url: "http://127.0.0.1:4174/DatasetDNA/",
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
