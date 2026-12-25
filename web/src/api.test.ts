import { describe, expect, it } from "vitest";

import { Api, ApiError } from "./api";

function fake(status: number, body: unknown, seen: string[] = []): typeof fetch {
  return (async (input: RequestInfo | URL) => {
    seen.push(String(input));
    return new Response(body === undefined ? "not json" : JSON.stringify(body), { status });
  }) as typeof fetch;
}

describe("Api", () => {
  it("returns the body on success", async () => {
    const api = new Api("", fake(200, { tables: 3 }));
    await expect(api.stats()).resolves.toEqual({ tables: 3 });
  });

  it("turns an API error into ApiError with its code and message", async () => {
    const api = new Api("", fake(404, { code: "not_found", message: "no such table" }));
    const err = await api.dataset("x:1").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).code).toBe("not_found");
    expect((err as ApiError).message).toBe("no such table");
  });

  it("handles a non-JSON error", async () => {
    const err = await new Api("", fake(502, undefined)).health().catch((e: unknown) => e);
    expect((err as ApiError).code).toBe("http_error");
  });

  it("reports an unreachable server", async () => {
    const down = (async () => {
      throw new TypeError("failed");
    }) as typeof fetch;
    const err = await new Api("", down).health().catch((e: unknown) => e);
    expect((err as ApiError).code).toBe("offline");
  });

  it("builds the map query only from set filters", async () => {
    const seen: string[] = [];
    const api = new Api("", fake(200, {}, seen));
    await api.graph({});
    await api.graph({ hub: "openml", kind: "parent", minConfidence: 0.5, familyMin: 3 });
    await api.graph({ kind: "all", familyMin: 1 });
    expect(seen).toEqual([
      "/api/graph",
      "/api/graph?hub=openml&type=parent&min_confidence=0.5&family_min=3",
      "/api/graph",
    ]);
  });

  it("encodes ids in paths", async () => {
    const seen: string[] = [];
    await new Api("", fake(200, {}, seen)).edge("openml:62", "a b");
    expect(seen[0]).toBe("/api/edges/openml:62/a%20b");
  });
});
