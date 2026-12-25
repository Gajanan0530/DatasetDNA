import { useCallback, useMemo } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";

import { ApiError, api } from "../api";
import { ErrorNote, Loading } from "../components/bits";
import { ResultView } from "../components/ResultView";
import { familyGraph, fmtInt, neighbourhood } from "../logic";
import type { DatasetOut, FamilyOut, RelativesOut } from "../types";
import { useApi } from "../useApi";

interface Loaded {
  ds: DatasetOut;
  rel: RelativesOut;
  fam: FamilyOut | null;
}

async function load(id: string): Promise<Loaded> {
  const [ds, rel] = await Promise.all([api.dataset(id), api.relatives(id)]);
  const fam = ds.family_id ? await api.family(ds.family_id) : null;
  return { ds, rel, fam };
}

function Summary({ ds, fam }: { ds: DatasetOut; fam: FamilyOut | null }) {
  const date = ds.upload_date ? (ds.date_year_only ? ds.upload_date.slice(0, 4) : ds.upload_date) : "unknown";
  return (
    <section className="card summary" aria-label="Summary">
      <dl>
        <dt>Id</dt>
        <dd>
          <code>{ds.id}</code>
        </dd>
        <dt>Hub</dt>
        <dd>{ds.hub}</dd>
        <dt>Size</dt>
        <dd>
          {fmtInt(ds.n_rows)} rows, {fmtInt(ds.n_cols)} columns
        </dd>
        <dt>Uploaded</dt>
        <dd>
          {date}
          {ds.date_year_only ? " (year only)" : ""}
        </dd>
        <dt>Licence</dt>
        <dd>{ds.licence || "unknown"}</dd>
        <dt>Family</dt>
        <dd>
          {fam ? (
            <>
              {fam.members.length} tables
              {fam.has_clear_root ? "" : " (no single clear root)"}
            </>
          ) : (
            "none"
          )}
        </dd>
        <dt>Source</dt>
        <dd>
          {ds.source_url ? (
            <a href={ds.source_url} rel="noopener noreferrer" target="_blank">
              Open on {ds.hub}
              <span className="sr-only"> (opens in a new tab)</span>
            </a>
          ) : (
            "unknown"
          )}
        </dd>
      </dl>
    </section>
  );
}

export function Dataset() {
  const { "*": splat = "" } = useParams();
  const id = decodeURIComponent(splat);
  const [params, setParams] = useSearchParams();
  const nav = useNavigate();
  const res = useApi<Loaded>(`ds:${id}`, () => load(id));
  const d = res.data;
  const graph = useMemo(() => {
    if (!d) return null;
    return d.fam ? familyGraph(d.fam, d.ds.id) : neighbourhood(d.rel, d.ds.name || d.ds.id);
  }, [d]);
  const loadEdge = useCallback((a: string, b: string) => api.edge(a, b), []);

  if (res.loading) return <Loading what="the dataset" />;
  if (res.error != null) {
    const missing = res.error instanceof ApiError && res.error.status === 404;
    return (
      <>
        <h1>{missing ? "Dataset not found" : "Dataset"}</h1>
        {missing ? (
          <p className="note" data-testid="not-found">
            There is no table <code>{id}</code> in this index. <Link to="/">Search again</Link>.
          </p>
        ) : (
          <ErrorNote error={res.error} />
        )}
      </>
    );
  }
  if (!d || !graph) return null;
  return (
    <>
      <h1>{d.ds.name || d.ds.id}</h1>
      <Summary ds={d.ds} fam={d.fam} />
      <ResultView
        focusId={d.ds.id}
        focusName={d.ds.name || d.ds.id}
        rel={d.rel}
        graph={graph}
        graphTitle={d.fam ? "Family tree" : "Relatives"}
        loadEdge={loadEdge}
        initialWith={params.get("with")}
        onSelectNode={(n) => n !== d.ds.id && nav(`/dataset/${n}`)}
        onSelectionChange={(other) => {
          if (other && other !== params.get("with")) setParams({ with: other }, { replace: true });
        }}
      />
    </>
  );
}
