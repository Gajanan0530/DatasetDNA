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

export const api = new Api();
