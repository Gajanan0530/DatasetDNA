import { useEffect, useId, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { api } from "../api";
import { ErrorNote, Loading, LowBadge } from "../components/bits";
import { Graph, Legend } from "../components/Graph";
import { KIND_LABEL, fmtInt, mapGraph, pct } from "../logic";
import type { GraphOut, LinkKind, StatsOut } from "../types";
import { useApi } from "../useApi";

interface Filters {
  hub: string;
  kind: LinkKind | "all";
  minConfidence: number;
  familyMin: number;
}

export function MapPage() {
  const nav = useNavigate();
  const id = useId();
  const [f, setF] = useState<Filters>({ hub: "", kind: "all", minConfidence: 0, familyMin: 2 });
  const [view, setView] = useState<"graph" | "table">("graph");
  const stats = useApi<StatsOut>("stats", () => api.stats());
  const key = JSON.stringify(f);
  const res = useApi<GraphOut>(key, () => api.graph(f));
  const [shown, setShown] = useState<GraphOut | null>(null);
  useEffect(() => {
    if (res.data) setShown(res.data);
  }, [res.data]);
  const data = useMemo(() => (shown ? mapGraph(shown) : null), [shown]);
  const names = useMemo(() => new Map((shown?.nodes ?? []).map((n) => [n.id, n.name || n.id])), [shown]);
  const hubs = Object.keys(stats.data?.hubs ?? {});

  return (
    <>
      <h1>Map of every family</h1>
      <p className="muted" style={{ maxWidth: "46rem" }}>
        Every table the index holds, with the links the model found. Click a table to open it. Use the filters to narrow the
        map; the table view lists the same links.
      </p>
      <form className="filters card" aria-label="Map filters" onSubmit={(e) => e.preventDefault()}>
        <div className="field">
          <label htmlFor={`${id}-hub`}>Hub</label>
          <select id={`${id}-hub`} value={f.hub} onChange={(e) => setF({ ...f, hub: e.target.value })}>
            <option value="">All hubs</option>
            {hubs.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-kind`}>Link type</label>
          <select id={`${id}-kind`} value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value as Filters["kind"] })}>
            <option value="all">All links</option>
            <option value="parent">Parent of</option>
            <option value="sibling">Sibling</option>
            <option value="related">Related, direction unknown</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-conf`}>Lowest confidence</label>
          <select id={`${id}-conf`} value={f.minConfidence} onChange={(e) => setF({ ...f, minConfidence: Number(e.target.value) })}>
            <option value={0}>Any</option>
            <option value={0.6}>60% (hide low confidence)</option>
            <option value={0.8}>80%</option>
            <option value={0.9}>90%</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-fam`}>Smallest family</label>
          <select id={`${id}-fam`} value={f.familyMin} onChange={(e) => setF({ ...f, familyMin: Number(e.target.value) })}>
            <option value={1}>1 (include loners)</option>
            <option value={2}>2 tables</option>
            <option value={3}>3 tables</option>
            <option value={5}>5 tables</option>
          </select>
        </div>
        <div className="field">
          <span id={`${id}-view`} style={{ fontWeight: 600, fontSize: "0.875rem" }}>
            View
          </span>
          <div className="row" role="group" aria-labelledby={`${id}-view`} style={{ gap: "0.4rem" }}>
            <button type="button" aria-pressed={view === "graph"} onClick={() => setView("graph")}>
              Graph
            </button>
            <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}>
              Table
            </button>
          </div>
        </div>
      </form>

      <p role="status" aria-live="polite" className="small muted" data-testid="map-count">
        {res.loading && !shown ? "" : shown && `${fmtInt(shown.nodes.length)} tables, ${fmtInt(shown.links.length)} links shown${shown.truncated ? ` (first ${fmtInt(shown.nodes.length)} of ${fmtInt(shown.total_nodes)}; narrow the filters)` : ""}.`}
      </p>
      {res.loading && !shown && <Loading what="the map" />}
      {res.error != null && <ErrorNote error={res.error} />}
      {shown && shown.nodes.length === 0 && (
        <p className="note" data-testid="map-empty">
          No table passes these filters.{" "}
          {stats.data?.tables === 0 ? "The index is empty." : "Try a smaller family size or a lower confidence."}
        </p>
      )}
      {data && shown && shown.nodes.length > 0 && view === "graph" && (
        <section className="card" aria-label="Map">
          <Graph
            data={data}
            layout="map"
            className="map"
            label={`Map: ${data.nodes.length} tables and ${data.links.length} links. Switch to the table view to read them.`}
            onSelectNode={(n) => nav(`/dataset/${n}`)}
            onSelectLink={(l) => {
              const link = data.links.find((x) => x.id === l);
              if (link) nav(`/dataset/${link.source}?with=${encodeURIComponent(link.target)}`);
            }}
          />
          <Legend />
        </section>
      )}
      {shown && shown.nodes.length > 0 && view === "table" && (
        <section className="card" aria-label="Map as a table">
          <table className="data" data-testid="map-table">
            <caption>Links between the tables shown</caption>
            <thead>
              <tr>
                <th scope="col">From</th>
                <th scope="col">Link</th>
                <th scope="col">To</th>
                <th scope="col" className="num">
                  Confidence
                </th>
              </tr>
            </thead>
            <tbody>
              {shown.links.map((l) => (
                <tr key={`${l.kind}-${l.source}-${l.target}`}>
                  <td>
                    <Link to={`/dataset/${l.source}`}>{names.get(l.source) ?? l.source}</Link>
                  </td>
                  <td>{KIND_LABEL[l.kind]}</td>
                  <td>
                    <Link to={`/dataset/${l.target}`}>{names.get(l.target) ?? l.target}</Link>
                  </td>
                  <td className="num">
                    {pct(l.confidence)} <LowBadge confidence={l.confidence} />
                  </td>
                </tr>
              ))}
              {shown.links.length === 0 && (
                <tr>
                  <td colSpan={4} className="muted">
                    No links between these tables.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}
