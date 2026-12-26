import { useEffect, useId, useRef, useState, type DragEvent } from "react";
import { Link, useNavigate } from "react-router-dom";

import { ApiError, DEMO, DEMO_READ_ONLY, api } from "../api";
import { ErrorNote, Loading } from "../components/bits";
import { fmtInt } from "../logic";
import type { DatasetListOut, HealthOut, StatsOut } from "../types";
import { useApi } from "../useApi";
import { saveLookup } from "./Lookup";

export function Coverage({ stats }: { stats: StatsOut }) {
  const hubs = Object.entries(stats.hubs)
    .map(([h, n]) => `${fmtInt(n)} from ${h}`)
    .join(", ");
  return (
    <p className="coverage" data-testid="coverage">
      Index: {fmtInt(stats.tables)} {stats.tables === 1 ? "table" : "tables"}
      {hubs ? ` (${hubs})` : ""}, {fmtInt(stats.pairs_scored)} pairs checked, {fmtInt(stats.parent_links)} parent links,{" "}
      {fmtInt(stats.families_with_2_or_more)} families of two or more.
    </p>
  );
}

function Search() {
  const [q, setQ] = useState("");
  const [debounced, setDebounced] = useState("");
  useEffect(() => {
    const t = setTimeout(() => setDebounced(q.trim()), 250);
    return () => clearTimeout(t);
  }, [q]);
  const res = useApi<DatasetListOut>(debounced ? `q:${debounced}` : null, () => api.search(debounced, 20));
  const id = useId();
  return (
    <section className="card" aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`}>Find a dataset</h2>
      <form role="search" onSubmit={(e) => { e.preventDefault(); setDebounced(q.trim()); }}>
        <label htmlFor={`${id}-q`} className="sr-only">
          Search by name or id
        </label>
        <input id={`${id}-q`} type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search by name or id, for example iris" autoComplete="off" aria-describedby={`${id}-count`} />
      </form>
      <div id={`${id}-count`} role="status" aria-live="polite" className="small muted" style={{ marginTop: "0.4rem" }}>
        {res.loading && "Searching…"}
        {res.data && debounced && (res.data.total === 0 ? "" : `${fmtInt(res.data.total)} ${res.data.total === 1 ? "match" : "matches"}${res.data.total > res.data.items.length ? `, first ${res.data.items.length} shown` : ""}`)}
      </div>
      {res.error != null && <ErrorNote error={res.error} />}
      {res.data && debounced && res.data.total === 0 && (
        <p className="note" data-testid="no-results">
          No table matches “{debounced}”. Try part of the name, or a hub id such as <code>openml:61</code>.
        </p>
      )}
      {res.data && res.data.items.length > 0 && (
        <ul className="results" data-testid="results">
          {res.data.items.map((d) => (
            <li key={d.id}>
              <Link to={`/dataset/${d.id}`}>
                <span>{d.name || d.id}</span>
                <span className="id">{d.id}</span>
                <span className="small muted" style={{ marginLeft: "auto" }}>
                  {d.n_rows != null ? `${fmtInt(d.n_rows)} rows` : ""}
                  {d.family_id ? " · in a family" : ""}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const ACCEPT = ".csv,.tsv,.txt,.parquet,.json";

function Upload({ health }: { health: HealthOut | null }) {
  const nav = useNavigate();
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const disabled = !health?.model_loaded || busy !== null;

  const send = async (file: File) => {
    setErr(null);
    setBusy(file.name);
    try {
      const out = file.name.toLowerCase().endsWith(".json") ? await api.lookupSketch(await file.text()) : await api.lookupFile(file);
      saveLookup(out, file.name);
      nav("/lookup");
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "The upload failed.");
    } finally {
      setBusy(null);
      if (input.current) input.current.value = "";
    }
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const f = e.dataTransfer.files[0];
    if (f && !disabled) void send(f);
  };

  return (
    <section className="card" aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`}>Check your own table</h2>
      {DEMO ? (
        <p className="note" data-testid="demo-no-upload">
          {DEMO_READ_ONLY} See the README's quick start.
        </p>
      ) : (
        <>
      {health && !health.model_loaded && (
        <p className="note warn" data-testid="no-model">
          Lookup is off: the model is not loaded on this server. Search and the map still work.
        </p>
      )}
      <label
        className={`dropzone${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        aria-disabled={disabled}
      >
        <input ref={input} type="file" accept={ACCEPT} disabled={disabled} data-testid="upload-input" onChange={(e) => { const f = e.target.files?.[0]; if (f) void send(f); }} />
        {busy ? (
          <span role="status">Checking {busy}…</span>
        ) : (
          <>
            <strong>Choose a file</strong> or drop it here
            <br />
            <span className="small muted">CSV, TSV or Parquet up to the server's size limit, or a sketch file (.json)</span>
          </>
        )}
      </label>
      {err && (
        <p className="error small" role="alert" data-testid="upload-error" style={{ marginTop: "0.6rem" }}>
          <strong>Could not check this file.</strong> {err}
        </p>
      )}
      <p className="small" style={{ marginTop: "0.75rem" }}>
        A file is fingerprinted, compared and deleted at once; nothing from it is kept. To keep your data on your machine, make
        the sketch locally and upload only that:
      </p>
      <pre className="cmd">datasetdna fingerprint my_table.csv -o my_table.sketch.json</pre>
      <p className="small muted" style={{ marginBottom: 0 }}>
        The sketch holds salted hashes and summary numbers, never your values.
      </p>
        </>
      )}
    </section>
  );
}

export function Home() {
  const stats = useApi<StatsOut>("stats", () => api.stats());
  const health = useApi<HealthOut>("health", () => api.health());
  return (
    <>
      <div className="hero" style={{ marginBottom: "1.25rem" }}>
        <h1>Where did this dataset come from?</h1>
        <p style={{ maxWidth: "46rem" }}>
          DatasetDNA reads public tables and works out their family tree from the contents: which table was made from which,
          how it was changed, and how sure the model is.
        </p>
        {stats.loading && <Loading what="the index" />}
        {stats.error != null && <ErrorNote error={stats.error} />}
        {stats.data && <Coverage stats={stats.data} />}
      </div>
      {stats.data && stats.data.tables === 0 && (
        <div className="note" data-testid="empty-index" style={{ marginBottom: "1.25rem" }}>
          <strong>The index is empty.</strong> Nothing has been crawled yet, so search and the map have nothing to show. Run{" "}
          <code>datasetdna crawl</code> to add tables.
        </div>
      )}
      <div className="grid-2">
        <Search />
        <Upload health={health.data} />
      </div>
      <p className="small muted">
        Or browse the <Link to="/map">map of every family</Link>.
      </p>
    </>
  );
}
