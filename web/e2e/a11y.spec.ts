import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

import { PORTS } from "../playwright.config";

// Every page, in light and dark: no serious or critical axe violation (WCAG 2.2 A/AA).
const PAGES: { name: string; url: string; ready: (p: Page) => Promise<void> }[] = [
  { name: "home", url: "/", ready: async (p) => void (await p.getByTestId("coverage").waitFor()) },
  {
    name: "home with results",
    url: "/",
    ready: async (p) => {
      await p.getByRole("searchbox").fill("table");
      await p.getByTestId("results").waitFor();
    },
  },
  { name: "result", url: "/dataset/fake:root", ready: async (p) => void (await p.getByTestId("evidence").waitFor()) },
  { name: "low confidence", url: "/dataset/fake:root?with=fake:cols", ready: async (p) => void (await p.getByTestId("low-note").waitFor()) },
  { name: "no relatives", url: "/dataset/fake:loner", ready: async (p) => void (await p.getByTestId("no-relatives").waitFor()) },
  { name: "not found", url: "/dataset/fake:nope", ready: async (p) => void (await p.getByText("Dataset not found").waitFor()) },
  { name: "map", url: "/map", ready: async (p) => void (await p.getByTestId("graph").waitFor()) },
  {
    name: "map table",
    url: "/map",
    ready: async (p) => {
      await p.getByRole("button", { name: "Table" }).click();
      await p.getByTestId("map-table").waitFor();
    },
  },
  { name: "empty index", url: `http://127.0.0.1:${PORTS.empty}/`, ready: async (p) => void (await p.getByTestId("empty-index").waitFor()) },
  { name: "no model", url: `http://127.0.0.1:${PORTS.noModel}/`, ready: async (p) => void (await p.getByTestId("no-model").waitFor()) },
];

for (const scheme of ["light", "dark"] as const) {
  for (const pg of PAGES) {
    test(`a11y: ${pg.name} (${scheme})`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(pg.url);
      await pg.ready(page);
      const res = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
      expect(res.passes.length).toBeGreaterThan(15); // axe really checked the page
      expect(res.passes.map((r) => r.id)).toContain("color-contrast");
      const bad = res.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
      expect(bad.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`)).toEqual([]);
    });
  }
}

test("a11y: the lookup result", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("upload-input").setInputFiles(new URL("./.tmp/upload.csv", import.meta.url).pathname);
  await page.getByTestId("evidence").waitFor();
  const res = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
  expect(res.violations.filter((v) => v.impact === "serious" || v.impact === "critical").map((v) => v.id)).toEqual([]);
});

test("the theme toggle wins over the system setting both ways", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto("/");
  const bg = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  expect(await bg()).toBe("rgb(11, 11, 11)");
  await page.getByLabel("Theme").selectOption("light");
  expect(await bg()).toBe("rgb(249, 249, 249)");
  await page.emulateMedia({ colorScheme: "light" });
  await page.getByLabel("Theme").selectOption("dark");
  expect(await bg()).toBe("rgb(11, 11, 11)");
});
