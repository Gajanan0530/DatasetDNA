import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

// Three fixture servers (tests/e2e/fixture_server.py): a small scripted index, an empty
// one, and one with no model. No network; the UI must be built first (npm run build).
const repo = fileURLToPath(new URL("..", import.meta.url));
const py = process.env.E2E_PYTHON ?? "uv run python";
const server = (port: number, mode: string) => ({
  command: `${py} -m tests.e2e.fixture_server --port ${port} --mode ${mode}`,
  cwd: repo,
  url: `http://127.0.0.1:${port}/api/health`,
  reuseExistingServer: !process.env.CI,
  timeout: 120_000,
});

export const PORTS = { normal: 8765, empty: 8766, noModel: 8767 } as const;

export default defineConfig({
  testDir: "e2e",
  testIgnore: ["screenshots.spec.ts"],
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: `http://127.0.0.1:${PORTS.normal}`, trace: "off", ...devices["Desktop Chrome"] },
  webServer: [server(PORTS.normal, "normal"), server(PORTS.empty, "empty"), server(PORTS.noModel, "no-model")],
});
