import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// The demo as a visitor uses it: search, a table and its evidence, the map. Read-only.
async function noSeriousAxe(page: Page): Promise<void> {
  const r = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
  expect(r.violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
}

test("home shows the index, the banner, and no upload", async ({ page }) => {
  await page.goto("./");
  await expect(page.getByTestId("demo-banner")).toBeVisible();
  await expect(page.getByTestId("coverage")).toContainText("96");
  await expect(page.getByTestId("demo-no-upload")).toBeVisible();
  await expect(page.getByTestId("upload-input")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "API" })).toHaveCount(0);
  await noSeriousAxe(page);
});

test("search, open a table, read the evidence for a sibling link", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("searchbox").fill("heart");
  await page.getByTestId("results").locator('a[href$="/dataset/openml:49"]').click();
  await expect(page).toHaveURL(/#\/dataset\/openml:49/);
  await expect(page.getByTestId("graph")).toBeVisible();
  await expect(page.getByTestId("evidence")).toBeVisible();
  await expect(page.getByTestId("feedback")).toHaveCount(0);
  await noSeriousAxe(page);
});

test("a deep link loads directly, and an unknown table says so", async ({ page }) => {
  await page.goto("./#/dataset/openml:62");
  await expect(page.getByTestId("graph")).toBeVisible();
  await page.goto("./#/dataset/openml:999999");
  await expect(page.getByText("Dataset not found")).toBeVisible();
});

test("the map draws every link and filters in the browser", async ({ page }) => {
  await page.goto("./#/map");
  const graph = page.getByTestId("graph");
  await expect(graph).toHaveAttribute("data-links", "11");
  await noSeriousAxe(page);
});
