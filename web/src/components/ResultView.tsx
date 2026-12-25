// The shared body of a result page (a crawled table or an uploaded one): the family
// tree with its list alternative, the "checked, not linked" note and the evidence panel.

import { useEffect, useMemo, useState } from "react";

import { RELATION_LABEL, flatRelatives, pairId, pct, type GraphData } from "../logic";
import type { EdgeOut, RelativesOut } from "../types";
import { ErrorNote, Loading, LowBadge } from "./bits";
import { Evidence } from "./Evidence";
import { Graph, Legend } from "./Graph";

interface Props {
  focusId: string;
  focusName: string;
  rel: RelativesOut;
  graph: GraphData;
  graphTitle: string;
  loadEdge: (a: string, b: string) => Promise<EdgeOut>;
  initialWith?: string | null;
  onSelectNode?: (id: string) => void;
  onSelectionChange?: (other: string | null) => void;
}

export function ResultView({ focusId, focusName, rel, graph, graphTitle, loadEdge, initialWith, onSelectNode, onSelectionChange }: Props) {
  const relatives = useMemo(() => flatRelatives(rel), [rel]);
  const linkEnds = useMemo(() => new Map(graph.links.map((l) => [l.id, [l.source, l.target] as const])), [graph]);
  const firstOther = initialWith && relatives.some((r) => r.id === initialWith) ? initialWith : relatives[0]?.id;
  const [selected, setSelected] = useState<string | null>(firstOther ? pairId(focusId, firstOther) : null);
  const [edge, setEdge] = useState<EdgeOut | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    setSelected(firstOther ? pairId(focusId, firstOther) : null);
  }, [focusId, firstOther]);

  useEffect(() => {
    if (!selected) {
      setEdge(null);
      return;
    }
    const ends = linkEnds.get(selected) ?? (selected.split("|") as [string, string]);
    let live = true;
    setEdge(null);
    setError(null);
    loadEdge(ends[0], ends[1]).then(
      (e) => live && setEdge(e),
      (e: unknown) => live && setError(e),
    );
    const other = ends[0] === focusId ? ends[1] : ends[1] === focusId ? ends[0] : null;
    onSelectionChange?.(other);
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  const none = relatives.length === 0;
  return (
    <div className="grid-2">
      <div>
        <section className="card" aria-labelledby="tree-h">
          <h2 id="tree-h">{graphTitle}</h2>
          {none ? (
            <div className="note" data-testid="no-relatives">
              <strong>No relatives found.</strong> We compared {focusName} with {rel.checked_not_linked} similar{" "}
              {rel.checked_not_linked === 1 ? "table" : "tables"} in the index and linked none of them. That can mean it has no
              public relatives here, or that they are not crawled yet.
            </div>
          ) : (
            <>
              <Graph
                data={graph}
                label={`${graphTitle}: ${graph.nodes.length} tables and ${graph.links.length} links. The same links are listed below.`}
                selectedLink={selected}
                onSelectLink={setSelected}
                onSelectNode={onSelectNode}
              />
              <Legend />
            </>
          )}
          {!none && (
            <>
              <h3 style={{ marginTop: "1rem" }}>Relatives of {focusName}</h3>
              <ul className="links" data-testid="relatives">
                {relatives.map((r) => {
                  const id = pairId(focusId, r.id);
                  return (
                    <li key={`${r.relation}-${r.id}`}>
                      <span className="rel">{RELATION_LABEL[r.relation]}</span>
                      <button type="button" aria-pressed={selected === id} onClick={() => setSelected(id)} aria-label={`Show evidence: ${RELATION_LABEL[r.relation]} ${r.name || r.id}, ${pct(r.confidence)}`}>
                        {r.name || r.id} <span className="muted small">({r.id})</span>
                      </button>
                      <span className="small" style={{ fontVariantNumeric: "tabular-nums" }}>
                        {pct(r.confidence)}
                      </span>
                      <LowBadge confidence={r.confidence} />
                    </li>
                  );
                })}
              </ul>
            </>
          )}
          {!none && (
            <p className="small muted" data-testid="checked-not-linked" style={{ marginTop: "0.75rem", marginBottom: 0 }}>
              Also checked and not linked: {rel.checked_not_linked} {rel.checked_not_linked === 1 ? "table" : "tables"}.
            </p>
          )}
        </section>
      </div>
      <div>
        <div className="card">
          {!selected && !none && <p className="muted">Pick a link in the tree or the list to see its evidence.</p>}
          {none && (
            <p className="muted" style={{ margin: 0 }}>
              No link to explain.
            </p>
          )}
          {selected && !edge && !error && <Loading what="the evidence" />}
          {error != null && <ErrorNote error={error} />}
          {edge && <Evidence key={selected ?? ""} edge={edge} />}
        </div>
      </div>
    </div>
  );
}
