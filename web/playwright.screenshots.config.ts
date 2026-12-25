import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

// Screenshots for the owner's review (not run on CI). Needs:
//   * the crawl index served by `datasetdna serve` (SHOTS_URL, default http://127.0.0.1:8000),
//   * the frozen model bundle, for the golden lookup server started below,
//   * a build of the UI (npm run build).
// Writes PNGs to docs/screenshots/.
const repo = fileURLToPath(new URL("..", import.meta.url));
const py = process.env.E2E_PYTHON ?? "uv run python";
const server = (module: string, port: number, extra = "") => ({
  command: `${py} -m ${module} --port ${port} ${extra}`.trim(),
  cwd: repo,
  url: `http://127.0.0.1:${port}/api/health`,
  reuseExistingServer: true,
  timeout: 180_000,
});

export default defineConfig({
  testDir: "e2e",
  testMatch: ["screenshots.spec.ts"],
  workers: 1,
  reporter: "list",
  use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2, trace: "off" },
  webServer: [
    server("tests.e2e.fixture_server", 8765, "--mode normal"),
    server("tests.e2e.fixture_server", 8766, "--mode empty"),
    server("tests.e2e.golden_server", 8770),
  ],
});
