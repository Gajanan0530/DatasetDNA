import { describe, expect, it } from "vitest";

import {
  LOW_CONFIDENCE,
  familyGraph,
  flatRelatives,
  isLow,
  lookupGraph,
  mapGraph,
  neighbourhood,
  pairId,
  pct,
  transformLabel,
} from "./logic";
import type { ColumnMatchOut, FamilyOut, RelativesOut } from "./types";

const rel: RelativesOut = {
  id: "h:b",
  parents: [{ id: "h:a", name: "A", relation: "parent", confidence: 0.9, direction_source: "model", sibling_reason: null, labels: [] }],
  children: [{ id: "h:c", name: "C", relation: "child", confidence: 0.5, direction_source: "upload_dates", sibling_reason: null, labels: [] }],
  siblings: [{ id: "h:d", name: "D", relation: "sibling", confidence: 0.7, direction_source: null, sibling_reason: "common_parent", labels: [] }],
  related: [],
  checked_not_linked: 4,
};

describe("low confidence", () => {
  it("is strictly below 0.6", () => {
    expect(LOW_CONFIDENCE).toBe(0.6);
    expect(isLow(0.59)).toBe(true);
    expect(isLow(0.6)).toBe(false);
    expect(isLow(null)).toBe(false);
  });
  it("formats percentages", () => {
    expect(pct(0.876)).toBe("88%");
  });
});

describe("graphs", () => {
  it("builds a neighbourhood with parents above and children below", () => {
    const g = neighbourhood(rel, "B");
    expect(g.nodes.map((n) => n.id).sort()).toEqual(["h:a", "h:b", "h:c", "h:d"]);
    expect(g.nodes.find((n) => n.id === "h:b")?.focus).toBe(true);
    const up = g.links.find((l) => l.source === "h:a");
    expect(up).toMatchObject({ target: "h:b", kind: "parent", low: false });
    const down = g.links.find((l) => l.target === "h:c");
    expect(down).toMatchObject({ source: "h:b", low: true, directionSource: "upload_dates" });
  });

  it("marks the upload node in a lookup", () => {
    const g = lookupGraph({ id: "upload:your-table", source: "file", n_rows: 1, n_cols: 1, candidates_checked: 3, relatives: { ...rel, id: "upload:your-table" }, edges: [] });
    expect(g.nodes.find((n) => n.upload)?.label).toBe("Your table");
  });

  it("keeps one link per pair, preferring the parent link", () => {
    const fam: FamilyOut = {
      id: "f",
      members: [],
      roots: ["h:a"],
      has_clear_root: true,
      parents: [{ parent: "h:a", child: "h:b", confidence: 0.8, direction_source: "model" }],
      related: [{ a: "h:a", b: "h:b", p_related: 0.9 }],
      siblings: [],
    };
    const g = familyGraph(fam, "h:a");
    expect(g.links).toHaveLength(1);
    expect(g.links[0]?.kind).toBe("parent");
  });

  it("prefers a sibling link over a related one", () => {
    const fam: FamilyOut = {
      id: "f", members: [], roots: [], has_clear_root: false, parents: [],
      related: [{ a: "h:a", b: "h:b", p_related: 0.9 }],
      siblings: [{ a: "h:a", b: "h:b", confidence: 0.7, reason: "model_sibling" }],
    };
    expect(familyGraph(fam, "h:a").links.map((l) => l.kind)).toEqual(["sibling"]);
  });

  it("maps the global graph", () => {
    const g = mapGraph({
      nodes: [{ id: "h:a", name: "", hub: "h", family_id: "f", family_size: 2 }],
      links: [{ source: "h:a", target: "h:b", kind: "sibling", confidence: 0.4, direction_source: null }],
      total_nodes: 1,
      truncated: false,
    });
    expect(g.nodes[0]?.label).toBe("h:a");
    expect(g.links[0]?.low).toBe(true);
  });

  it("orders pair ids", () => {
    expect(pairId("b", "a")).toBe(pairId("a", "b"));
  });

  it("flattens relatives in a fixed order", () => {
    expect(flatRelatives(rel).map((x) => x.relation)).toEqual(["parent", "child", "sibling"]);
  });
});

describe("transform labels", () => {
  const base: ColumnMatchOut = { child: "x", parent: "x", score: 1, transform: "exact", step: null, factor: null, offset: null, n_bins: null };
  it.each([
    [{ transform: "exact" }, "same values"],
    [{ transform: "rounded", step: 1000 }, "rounded to 1,000"],
    [{ transform: "scaled", factor: 2.54 }, "× 2.54"],
    [{ transform: "scaled", factor: 1.8, offset: 32 }, "× 1.8 + 32"],
    [{ transform: "binned", n_bins: 5 }, "binned into 5"],
    [{ transform: "recoded" }, "categories renamed"],
    [{ transform: "unknown" }, "changed, kind unknown"],
  ])("%o -> %s", (change, label) => {
    expect(transformLabel({ ...base, ...change })).toBe(label);
  });
});
