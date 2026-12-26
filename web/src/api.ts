// A small typed client for the DatasetDNA API. Every failure becomes an ApiError that
// carries the server's own code and plain message (the API never sends traces or values).

import type {
  DatasetListOut,
  DatasetOut,
  EdgeOut,
  EdgeType,
  ErrorOut,
  FamilyOut,
  GraphOut,
  HealthOut,
  LinkKind,
  LookupOut,
  RelativesOut,
  StatsOut,
  Verdict,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

type Fetch = typeof fetch;

function isErrorOut(x: unknown): x is ErrorOut {
  return (
    typeof x === "object" &&
    x !== null &&
    typeof (x as ErrorOut).code === "string" &&
    typeof (x as ErrorOut).message === "string"
  );
}

export function enc(id: string): string {
  // Ids such as "openml:62" are safe in a path; encode anything else.
  return id.split("/").map((p) => encodeURIComponent(p).replace(/%3A/gi, ":")).join("/");
}

export class Api {
  private readonly base: string;
  private readonly fetcher: Fetch;

  constructor(base = "", fetcher: Fetch = (...a) => fetch(...a)) {
    this.base = base;
    this.fetcher = fetcher;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    let res: Response;
    try {
      res = await this.fetcher(this.base + path, init);
    } catch {
      throw new ApiError(0, "offline", "The server could not be reached.");
    }
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      body = null;
    }
    if (!res.ok) {
      if (isErrorOut(body)) throw new ApiError(res.status, body.code, body.message);
      throw new ApiError(res.status, "http_error", `The server answered ${res.status}.`);
    }
    return body as T;
  }

  health(): Promise<HealthOut> {
    return this.request("/api/health");
  }

  stats(): Promise<StatsOut> {
    return this.request("/api/stats");
  }

  search(q: string, limit = 20): Promise<DatasetListOut> {
    const p = new URLSearchParams({ q, limit: String(limit) });
    return this.request(`/api/datasets?${p}`);
  }

  dataset(id: string): Promise<DatasetOut> {
    return this.request(`/api/datasets/${enc(id)}`);
  }

  relatives(id: string): Promise<RelativesOut> {
    return this.request(`/api/datasets/${enc(id)}/relatives`);
  }

  edge(a: string, b: string): Promise<EdgeOut> {
    return this.request(`/api/edges/${enc(a)}/${enc(b)}`);
  }

  family(id: string): Promise<FamilyOut> {
    return this.request(`/api/families/${enc(id)}`);
  }

  graph(f: { hub?: string; kind?: LinkKind | "all"; minConfidence?: number; familyMin?: number }): Promise<GraphOut> {
    const p = new URLSearchParams();
    if (f.hub) p.set("hub", f.hub);
    if (f.kind && f.kind !== "all") p.set("type", f.kind);
    if (f.minConfidence) p.set("min_confidence", String(f.minConfidence));
    if (f.familyMin && f.familyMin > 1) p.set("family_min", String(f.familyMin));
    const q = p.toString();
    return this.request(`/api/graph${q ? `?${q}` : ""}`);
  }

  lookupFile(file: File): Promise<LookupOut> {
    const form = new FormData();
    form.append("file", file);
    return this.request("/api/lookup", { method: "POST", body: form });
  }

  /** A sketch file written by `datasetdna fingerprint`: sent as it is, as JSON. */
  lookupSketch(text: string): Promise<LookupOut> {
    return this.request("/api/lookup", { method: "POST", headers: { "Content-Type": "application/json" }, body: text });
  }

  feedback(a: string, b: string, verdict: Verdict, shown: { edge_type: EdgeType; parent: string | null }): Promise<{ stored: boolean }> {
    return this.request("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a, b, verdict, shown }),
    });
  }
}

// ------------------------------------------------------------------ the read-only demo

/** The public demo on GitHub Pages (D-086) reads files exported by `eval/export_demo.py`. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
export const DEMO_READ_ONLY =
  "This is a read-only demo of an index of public OpenML tables. To check your own table, run DatasetDNA on your machine.";

/** An id as a file name: the same rule as `file_id` in eval/export_demo.py. */
export function fileId(id: string): string {
  return id.replace(/[:/]/g, "_");
}

/** The server's search: id or name contains `q` (case ignored), in id order. */
export function searchList(all: DatasetListOut, q: string, limit: number): DatasetListOut {
  const needle = q.trim().toLowerCase();
  const hits = all.items.filter((d) => !needle || d.id.toLowerCase().includes(needle) || d.name.toLowerCase().includes(needle));
  return { items: hits.slice(0, Math.max(1, Math.min(limit, 200))), total: hits.length };
}

type GraphFilter = Parameters<Api["graph"]>[0];

/** The server's map filters: nodes by hub and family size, links by kind and confidence between kept nodes. */
export function filterGraph(g: GraphOut, f: GraphFilter): GraphOut {
  const nodes = g.nodes.filter((n) => (!f.hub || n.hub === f.hub) && n.family_size >= (f.familyMin ?? 1));
  const keep = new Set(nodes.map((n) => n.id));
  const links = g.links.filter(
    (l) =>
      keep.has(l.source) &&
      keep.has(l.target) &&
      (!f.kind || f.kind === "all" || l.kind === f.kind) &&
      l.confidence >= (f.minConfidence ?? 0),
  );
  return { nodes, links, total_nodes: nodes.length, truncated: false };
}

export class StaticApi {
  private readonly base: string;
  private readonly fetcher: Fetch;
  private readonly cache = new Map<string, Promise<unknown>>();

  constructor(base: string, fetcher: Fetch = (...a) => fetch(...a)) {
    this.base = base;
    this.fetcher = fetcher;
  }

  private file<T>(path: string): Promise<T> {
    let hit = this.cache.get(path);
    if (!hit) {
      hit = (async () => {
        let res: Response;
        try {
          res = await this.fetcher(this.base + path);
        } catch {
          throw new ApiError(0, "offline", "The demo data could not be loaded.");
        }
        const notFound = new ApiError(404, "not_found", "no such table, pair or family in this index");
        if (res.status === 404) throw notFound;
        if (!res.ok) throw new ApiError(res.status, "http_error", `The demo data answered ${res.status}.`);
        try {
          return await res.json();
        } catch {
          throw notFound; // a host that answers a missing file with the app's own page
        }
      })();
      hit.catch(() => this.cache.delete(path));
      this.cache.set(path, hit);
    }
    return hit as Promise<T>;
  }

  private readOnly<T>(): Promise<T> {
    return Promise.reject(new ApiError(403, "demo_read_only", DEMO_READ_ONLY));
  }

  health(): Promise<HealthOut> {
    return this.file("health.json");
  }

  stats(): Promise<StatsOut> {
    return this.file("stats.json");
  }

  async search(q: string, limit = 20): Promise<DatasetListOut> {
    return searchList(await this.file<DatasetListOut>("datasets.json"), q, limit);
  }

  dataset(id: string): Promise<DatasetOut> {
    return this.file(`datasets/${fileId(id)}.json`);
  }

  relatives(id: string): Promise<RelativesOut> {
    return this.file(`relatives/${fileId(id)}.json`);
  }

  edge(a: string, b: string): Promise<EdgeOut> {
    const [x, y] = a < b ? [a, b] : [b, a];
    return this.file(`edges/${fileId(x)}__${fileId(y)}.json`);
  }

  family(id: string): Promise<FamilyOut> {
    return this.file(`families/${fileId(id)}.json`);
  }

  async graph(f: GraphFilter): Promise<GraphOut> {
    return filterGraph(await this.file<GraphOut>("graph.json"), f);
  }

  lookupFile(_file: File): Promise<LookupOut> {
    return this.readOnly();
  }

  lookupSketch(_text: string): Promise<LookupOut> {
    return this.readOnly();
  }

  feedback(_a: string, _b: string, _verdict: Verdict, _shown: { edge_type: EdgeType; parent: string | null }): Promise<{ stored: boolean }> {
    return this.readOnly();
  }
}

export type Client = Pick<Api, keyof Api>;

export const api: Client = DEMO ? new StaticApi(`${import.meta.env.BASE_URL}demo-data/`) : new Api();
