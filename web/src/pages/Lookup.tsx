import { useCallback, useMemo } from "react";
import { Link, useNavigate } from "react-router-dom";

import { ApiError } from "../api";
import { ResultView } from "../components/ResultView";
import { fmtInt, lookupGraph, pairId } from "../logic";
import type { EdgeOut, LookupOut } from "../types";

const KEY = "datasetdna.lookup";

interface Saved {
  lookup: LookupOut;
  fileName: string;
}

/** Keep the last answer for this tab only, so a reload still shows it. It holds the
 * API's answer (names, ids and scores), never the file. */
export function saveLookup(lookup: LookupOut, fileName: string): void {
  sessionStorage.setItem(KEY, JSON.stringify({ lookup, fileName } satisfies Saved));
}

function readLookup(): Saved | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Saved) : null;
  } catch {
    return null;
  }
}

export function Lookup() {
  const nav = useNavigate();
  const saved = useMemo(readLookup, []);
  const lk = saved?.lookup;
  const graph = useMemo(() => (lk ? lookupGraph(lk) : null), [lk]);
  const edges = useMemo(() => new Map((lk?.edges ?? []).map((e) => [pairId(e.a, e.b), e])), [lk]);
  const loadEdge = useCallback(
    async (a: string, b: string): Promise<EdgeOut> => {
      const e = edges.get(pairId(a, b));
      if (!e) throw new ApiError(404, "not_found", "No evidence was returned for this pair.");
      return e;
    },
    [edges],
  );

  if (!lk || !graph || !saved) {
    return (
      <>
        <h1>Your table</h1>
        <p className="note">
          No lookup yet in this tab. <Link to="/">Upload a table or a sketch</Link> on the home page.
        </p>
      </>
    );
  }
  return (
    <>
      <h1>Your table: {saved.fileName}</h1>
      <section className="card summary" aria-label="Summary">
        <dl>
          <dt>Read from</dt>
          <dd>{lk.source === "file" ? "the uploaded file (deleted after fingerprinting)" : "the uploaded sketch"}</dd>
          <dt>Size</dt>
          <dd>
            {fmtInt(lk.n_rows)} rows, {fmtInt(lk.n_cols)} columns
          </dd>
          <dt>Compared with</dt>
          <dd>{fmtInt(lk.candidates_checked)} similar tables in the index</dd>
        </dl>
        <p className="small muted" style={{ margin: "0.75rem 0 0" }}>
          Nothing from your table was stored. Upload dates are unknown for your table, so a direction tie-break by date is not
          possible.
        </p>
      </section>
      <ResultView
        focusId={lk.id}
        focusName="your table"
        rel={lk.relatives}
        graph={graph}
        graphTitle="Your table and its relatives"
        loadEdge={loadEdge}
        onSelectNode={(id) => id !== lk.id && nav(`/dataset/${id}`)}
      />
    </>
  );
}
