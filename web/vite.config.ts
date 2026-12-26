import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Dev: `npm run dev` on 5173 proxies /api to `datasetdna serve` on 8000.
// Build: web/dist, served by Flask at / (one origin, no CORS).
// Demo (VITE_DEMO=1, D-086): a static site for GitHub Pages under /DatasetDNA/, reading the
// files `eval/export_demo.py` writes to demo-public/demo-data. A normal build ships none of them.
const demo = process.env.VITE_DEMO === "1";

export default defineConfig({
  plugins: [react()],
  base: demo ? "/DatasetDNA/" : "/",
  publicDir: demo ? "demo-public" : "public",
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 900 },
  test: { include: ["src/**/*.test.ts"], environment: "node" },
});
