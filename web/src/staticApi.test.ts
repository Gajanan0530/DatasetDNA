import { describe, expect, it } from "vitest";

import { ApiError, StaticApi, fileId, filterGraph, searchList } from "./api";
import type { DatasetListOut, DatasetOut, GraphOut } from "./types";

function files(map: Record<string, unknown>, seen: string[] = []): typeof fetch {
  return (async (input: RequestInfo | URL) => {
    const path = String(input);
    seen.push(path);
    return path in map ? new Response(JSON.stringify(map[path]), { status: 200 }) : new Response("<html>", { status: 404 });
  }) as typeof fetch;
}

const ds = (id: string, name: string): DatasetOut =>
  ({ id, name, hub: "openml", family_id: null }) as unknown as DatasetOut;

const LIST: DatasetListOut = { items: [ds("openml:10", "lymph"), ds("openml:11", "balance-scale"), ds("openml:62", "zoo")], total: 3 };

const GRAPH = {
  nodes: [
    { id: "a:1", name: "a", hub: "openml", family_id: "f", family_size: 2 },
    { id: "a:2", name: "b", hub: "openml", family_id: "f", family_size: 2 },
    { id: "u:3", name: "c", hub: "uci", family_id: null, family_size: 1 },
  ],
  links: [
    { source: "a:1", target: "a:2", kind: "parent", confidence: 0.9 },
    { source: "a:2", target: "u:3", kind: "related", confidence: 0.5 },
  ],
  total_nodes: 3,
  truncated: false,
} as unknown as GraphOut;

describe("the demo's files", () => {
  it("names files from ids like the exporter", () => {
    expect(fileId("openml:62")).toBe("openml_62");
    expect(fileId("fam:openml:6/x")).toBe("fam_openml_6_x");
  });

  it("reads a table and an edge in either order from one file", async () => {
    const seen: string[] = [];
    const api = new StaticApi("/d/", files({ "/d/datasets/openml_62.json": ds("openml:62", "zoo"), "/d/edges/openml_1__openml_2.json": { a: "openml:1" } }, seen));
    await expect(api.dataset("openml:62")).resolves.toMatchObject({ name: "zoo" });
    await expect(api.edge("openml:2", "openml:1")).resolves.toEqual({ a: "openml:1" });
    await expect(api.edge("openml:1", "openml:2")).resolves.toEqual({ a: "openml:1" });
    expect(seen.filter((p) => p.includes("edges"))).toHaveLength(1); // cached
  });

  it("turns a missing file into the server's not_found", async () => {
    const err = await new StaticApi("/d/", files({})).dataset("x:1").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).code).toBe("not_found");
  });

  it("treats a page that is not JSON as not found", async () => {
    const html = (async () => new Response("<html>", { status: 200 })) as unknown as typeof fetch;
    const err = await new StaticApi("/d/", html).relatives("x:1").catch((e: unknown) => e);
    expect((err as ApiError).code).toBe("not_found");
  });

  it("refuses uploads and feedback", async () => {
    const api = new StaticApi("/d/", files({}));
    for (const p of [api.lookupSketch("{}"), api.feedback("a", "b", "right", { edge_type: "SIBLING", parent: null })]) {
      const err = await p.catch((e: unknown) => e);
      expect((err as ApiError).code).toBe("demo_read_only");
    }
  });
});

describe("search and map filters in the browser", () => {
  it("matches id or name, case ignored, and caps the limit", () => {
    expect(searchList(LIST, "ZOO", 20).items.map((d) => d.id)).toEqual(["openml:62"]);
    expect(searchList(LIST, "openml:1", 20).total).toBe(2);
    expect(searchList(LIST, "", 1)).toMatchObject({ total: 3, items: [{ id: "openml:10" }] });
  });

  it("keeps nodes by hub and family size, links by kind and confidence", () => {
    expect(filterGraph(GRAPH, {}).links).toHaveLength(2);
    expect(filterGraph(GRAPH, { hub: "openml" })).toMatchObject({ total_nodes: 2, links: [{ kind: "parent" }] });
    expect(filterGraph(GRAPH, { familyMin: 2 }).nodes.map((n) => n.id)).toEqual(["a:1", "a:2"]);
    expect(filterGraph(GRAPH, { kind: "related" }).links).toHaveLength(1);
    expect(filterGraph(GRAPH, { minConfidence: 0.8 }).links).toHaveLength(1);
  });

  it("gives the same answer as the server's export on the real files", async () => {
    const { readFileSync } = await import("node:fs");
    const g = JSON.parse(readFileSync("demo-public/demo-data/graph.json", "utf8")) as GraphOut;
    const all = filterGraph(g, {});
    expect(all.links).toHaveLength(g.links.length);
    expect(all.total_nodes).toBe(g.total_nodes);
  });
});
