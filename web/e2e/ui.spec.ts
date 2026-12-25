import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

import { PORTS } from "../playwright.config";

const at = (port: number, path: string) => `http://127.0.0.1:${port}${path}`;
const UPLOAD = fileURLToPath(new URL("./.tmp/upload.csv", import.meta.url));

async function graphCounts(page: Page) {
  const g = page.getByTestId("graph");
  await expect(g).toBeVisible();
  return { nodes: Number(await g.getAttribute("data-nodes")), links: Number(await g.getAttribute("data-links")) };
}

test.describe("home", () => {
  test("shows the coverage line", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Where did this dataset come from?");
    await expect(page.getByTestId("coverage")).toContainText("4 tables (4 from fake), 6 pairs checked, 2 parent links");
  });

  test("search finds a table and opens it", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("searchbox").fill("root");
    const hit = page.getByTestId("results").getByRole("link", { name: /table root/ });
    await expect(hit).toBeVisible();
    await hit.click();
    await expect(page).toHaveURL(/\/dataset\/fake:root/);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("table root");
  });

  test("a search with no match says so", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("searchbox").fill("zzzz-no-such-table");
    await expect(page.getByTestId("no-results")).toContainText("No table matches");
  });
});

test.describe("result page", () => {
  test("draws the family tree and fills the evidence panel", async ({ page }) => {
    await page.goto("/dataset/fake:root");
    expect(await graphCounts(page)).toEqual({ nodes: 3, links: 3 });
    await expect(page.getByTestId("relatives").getByRole("listitem")).toHaveCount(2);
    const ev = page.getByTestId("evidence");
    await expect(ev.getByTestId("verdict")).toHaveText("table root is the parent of table rows");
    await expect(ev.getByRole("meter")).toHaveAttribute("aria-valuenow", "86");
    await expect(ev.getByTestId("why")).toContainText("Direction from the model");
    await expect(ev.getByTestId("columns").getByRole("row")).toHaveCount(6); // header + 5 columns
    await expect(ev.getByTestId("low-badge")).toHaveCount(0);
    await expect(page.getByTestId("checked-not-linked")).toContainText("1 table");
    await expect(page).toHaveURL(/with=fake%3Arows|with=fake:rows/);
  });

  test("a low-confidence link is marked with an icon and words", async ({ page }) => {
    await page.goto("/dataset/fake:root");
    await page.getByRole("button", { name: /table cols/ }).click();
    const ev = page.getByTestId("evidence");
    await expect(ev.getByTestId("verdict")).toHaveText("table root is the parent of table cols");
    await expect(ev.getByTestId("low-badge")).toHaveText("Low confidence");
    await expect(ev.getByTestId("low-note")).toContainText("Below 60%");
    await expect(ev.getByRole("meter")).toHaveAttribute("aria-valuetext", "50%, low confidence");
    await expect(page.getByTestId("relatives").getByTestId("low-badge")).toHaveCount(1);
  });

  test("clicking a link in the tree selects it", async ({ page }) => {
    await page.goto("/dataset/fake:rows");
    await graphCounts(page);
    await page.evaluate(() => {
      const cy = (window as unknown as { __cy: { getElementById(id: string): { emit(e: string): void } } }).__cy;
      cy.getElementById("fake:cols|fake:rows").emit("tap");
    });
    await expect(page.getByTestId("verdict")).toHaveText("table cols and table rows are siblings: they share a parent");
    await expect(page.getByTestId("sibling-note")).toContainText("“not related” (4% chance related)");
    await expect(page.getByTestId("low-badge").first()).toBeVisible();
    await expect(page.getByRole("button", { name: /table cols/ })).toHaveAttribute("aria-pressed", "true");
  });

  test("feedback is stored once and counted", async ({ page, request }) => {
    const before = (await (await request.get("/api/stats")).json()).feedback as number;
    await page.goto("/dataset/fake:root?with=fake:cols");
    const fb = page.getByTestId("feedback");
    await fb.getByRole("button", { name: "Looks wrong" }).click();
    await expect(fb.getByRole("status")).toContainText("Thanks");
    await expect(fb.getByRole("button", { name: "Looks wrong" })).toHaveAttribute("aria-pressed", "true");
    await expect(fb.getByRole("button", { name: "Looks right" })).toBeDisabled();
    expect((await (await request.get("/api/stats")).json()).feedback).toBe(before + 1);
  });

  test("a table with no relatives says how many were checked", async ({ page }) => {
    await page.goto("/dataset/fake:loner");
    await expect(page.getByTestId("no-relatives")).toContainText("with 3 similar tables");
    await expect(page.getByTestId("graph")).toHaveCount(0);
  });

  test("an unknown table is a clear not-found", async ({ page }) => {
    await page.goto("/dataset/fake:nope");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Dataset not found");
  });
});

test.describe("lookup", () => {
  test("an uploaded CSV gets its relatives, and nothing is kept", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("upload-input").setInputFiles(UPLOAD);
    await expect(page).toHaveURL(/\/lookup$/);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Your table: upload.csv");
    await expect(page.getByText("the uploaded file (deleted after fingerprinting)")).toBeVisible();
    await expect(page.getByTestId("relatives").getByRole("listitem").first()).toBeVisible();
    await expect(page.getByTestId("evidence").getByTestId("verdict")).toContainText("is the parent of your table");
    await page.reload(); // the answer survives a reload of this tab
    await expect(page.getByTestId("evidence")).toBeVisible();
  });

  test("a file the server refuses shows its reason", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("upload-input").setInputFiles({ name: "x.csv", mimeType: "text/csv", buffer: Buffer.from([0x80, 0x00, 0x01]) });
    await expect(page.getByTestId("upload-error")).toBeVisible();
  });
});

test.describe("map", () => {
  test("filters change what is shown, and the table view matches", async ({ page }) => {
    await page.goto("/map");
    expect(await graphCounts(page)).toEqual({ nodes: 3, links: 3 });
    await page.getByLabel("Smallest family").selectOption("1");
    await expect(page.getByTestId("map-count")).toHaveText("4 tables, 3 links shown.");
    await page.getByLabel("Link type").selectOption("parent");
    await expect(page.getByTestId("map-count")).toHaveText("4 tables, 2 links shown.");
    await page.getByLabel("Lowest confidence").selectOption("0.6");
    await expect(page.getByTestId("map-count")).toHaveText("4 tables, 1 links shown.");
    await page.getByRole("button", { name: "Table" }).click();
    await expect(page.getByTestId("map-table").locator("tbody tr")).toHaveCount(1);
    await page.getByLabel("Smallest family").selectOption("5");
    await expect(page.getByTestId("map-empty")).toBeVisible();
  });
});

test.describe("states", () => {
  test("an empty index", async ({ page }) => {
    await page.goto(at(PORTS.empty, "/"));
    await expect(page.getByTestId("empty-index")).toContainText("The index is empty");
    await page.goto(at(PORTS.empty, "/map"));
    await expect(page.getByTestId("map-empty")).toContainText("The index is empty");
  });

  test("no model: lookup is off and says why", async ({ page }) => {
    await page.goto(at(PORTS.noModel, "/"));
    await expect(page.getByTestId("no-model")).toContainText("the model is not loaded");
    await expect(page.getByTestId("upload-input")).toBeDisabled();
    await page.getByRole("searchbox").fill("root"); // search still works
    await expect(page.getByTestId("results")).toBeVisible();
  });

  test("a lookup page with nothing to show", async ({ page }) => {
    await page.goto("/lookup");
    await expect(page.getByText("No lookup yet in this tab")).toBeVisible();
  });
});

test("keyboard only: search, open, pick a link", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab"); // skip link
  await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
  await page.getByRole("searchbox").focus();
  await page.keyboard.type("root");
  const hit = page.getByTestId("results").getByRole("link").first();
  await expect(hit).toBeVisible();
  await hit.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/dataset\/fake:root/);
  const cols = page.getByRole("button", { name: /table cols/ });
  await cols.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("verdict")).toHaveText("table root is the parent of table cols");
});
