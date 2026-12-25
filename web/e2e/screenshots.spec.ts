import { fileURLToPath } from "node:url";

import { test, type Page } from "@playwright/test";

// Screenshots for the owner's review (Phase 10 human checkpoint). Not part of CI.
const CRAWL = process.env.SHOTS_URL ?? "http://127.0.0.1:8000";
const FIXTURE = "http://127.0.0.1:8765";
const EMPTY = "http://127.0.0.1:8766";
const GOLDEN = "http://127.0.0.1:8770";
const OUT = fileURLToPath(new URL("../../docs/screenshots/", import.meta.url));
const B_CSV = fileURLToPath(new URL("./.tmp/golden_B.csv", import.meta.url));

async function shot(page: Page, name: string) {
  await page.waitForTimeout(400); // let the graph finish drawing
  await page.screenshot({ path: `${OUT}${name}.png`, fullPage: true });
}

test("01 home, crawl index, search", async ({ page }) => {
  await page.goto(`${CRAWL}/`);
  await page.getByTestId("coverage").waitFor();
  await page.getByRole("searchbox").fill("zoo");
  await page.getByTestId("results").waitFor();
  await shot(page, "01-home-search");
});

test("02 result page, zoo (crawl index)", async ({ page }) => {
  await page.goto(`${CRAWL}/dataset/openml:62`);
  await page.getByTestId("evidence").waitFor();
  await shot(page, "02-result-zoo");
});

test("03 map, crawl index", async ({ page }) => {
  await page.goto(`${CRAWL}/map`);
  await page.getByTestId("graph").waitFor();
  await shot(page, "03-map");
});

test("04 map, table view, dark", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto(`${CRAWL}/map`);
  await page.getByRole("button", { name: "Table" }).click();
  await page.getByTestId("map-table").waitFor();
  await shot(page, "04-map-table-dark");
});

test("05 result page, dark (crawl index)", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto(`${CRAWL}/dataset/openml:51`);
  await page.getByTestId("evidence").waitFor();
  await shot(page, "05-result-heart-dark");
});

test("06 low confidence (test fixture: the crawl index has no link below 60%)", async ({ page }) => {
  await page.goto(`${FIXTURE}/dataset/fake:root?with=fake:cols`);
  await page.getByTestId("low-note").waitFor();
  await shot(page, "06-low-confidence-fixture");
});

test("07 no relatives (crawl index)", async ({ page, request }) => {
  const g = await (await request.get(`${CRAWL}/api/graph`)).json();
  const linked = new Set<string>(g.links.flatMap((l: { source: string; target: string }) => [l.source, l.target]));
  const loner = g.nodes.map((n: { id: string }) => n.id).find((id: string) => !linked.has(id));
  await page.goto(`${CRAWL}/dataset/${loner}`);
  await page.getByTestId("no-relatives").waitFor();
  await shot(page, "07-no-relatives");
});

test("08 empty index (test fixture)", async ({ page }) => {
  await page.goto(`${EMPTY}/`);
  await page.getByTestId("empty-index").waitFor();
  await shot(page, "08-empty-index-fixture");
});

test("09 golden lookup: upload B against A, D, E", async ({ page }) => {
  await page.goto(`${GOLDEN}/`);
  await page.getByTestId("upload-input").setInputFiles(B_CSV);
  await page.getByTestId("evidence").waitFor();
  await shot(page, "09-golden-lookup");
});
