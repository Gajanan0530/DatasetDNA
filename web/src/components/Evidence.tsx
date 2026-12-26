// The evidence panel for one link: verdict, confidence, why this direction, the
// evidence sentences, the column mapping and the feedback buttons. Everything here is
// column names and aggregate figures from the API; no cell value is ever shown.

import { useState } from "react";

import { ApiError, DEMO, api } from "../api";
import { directionSourceLabel, isLow, pct, transformLabel } from "../logic";
import type { EdgeOut, Verdict } from "../types";
import { ConfidenceMeter, LowBadge } from "./bits";

const IN_GRAPH: Record<EdgeOut["in_graph"], string> = {
  parent_link: "In the tree as a parent link.",
  dropped: "Scored as a parent link, but left out of the tree to keep it a tree (a stronger path explains it).",
  related: "In the graph as related; the direction is not known.",
  sibling: "In the graph as siblings. Siblings have no direction.",
  not_linked: "Not linked: the model judged these unrelated.",
};

/** Siblings by a shared parent can be pairs the model itself judged unrelated. */
function siblingByParent(e: EdgeOut): boolean {
  return e.in_graph === "sibling" && e.edge_type !== "SIBLING";
}

function verdictText(e: EdgeOut): string {
  if (siblingByParent(e)) return `${e.a_name} and ${e.b_name} are siblings: they share a parent`;
  if (e.edge_type === "PARENT_OF" && e.parent && e.child) {
    const p = e.parent === e.a ? e.a_name : e.b_name;
    const c = e.child === e.a ? e.a_name : e.b_name;
    return `${p} is the parent of ${c}`;
  }
  if (e.edge_type === "PARENT_OF") return `${e.a_name} and ${e.b_name} are related; direction undetermined`;
  if (e.edge_type === "SIBLING") return `${e.a_name} and ${e.b_name} are siblings`;
  return `${e.a_name} and ${e.b_name} are not related`;
}

export function Evidence({ edge }: { edge: EdgeOut }) {
  const unrelated = edge.edge_type === "UNRELATED" && edge.in_graph !== "sibling";
  const bySibling = siblingByParent(edge);
  const conf = edge.confidence ?? edge.p_related;
  const cols = edge.columns;
  const evidence = [...new Set(edge.evidence)]; // two features can give the same sentence
  return (
    <section aria-labelledby="evidence-h" data-testid="evidence">
      <h2 id="evidence-h">Evidence</h2>
      <p className="row" style={{ marginBottom: "0.25rem" }}>
        <strong data-testid="verdict">{verdictText(edge)}</strong>
        {!unrelated && <LowBadge confidence={conf} />}
      </p>
      <p className="small muted" style={{ marginBottom: 0 }}>
        {unrelated ? "Chance they are related (calibrated)" : "Confidence (calibrated)"}
      </p>
      <ConfidenceMeter value={conf} label={unrelated ? "Chance these tables are related" : "Confidence in this link"} lowState={!unrelated} />
      {!unrelated && isLow(conf) && (
        <p className="note warn small" data-testid="low-note">
          Below 60%. Treat this as a lead to check, not a finding.
        </p>
      )}
      <p className="small muted">{IN_GRAPH[edge.in_graph]}</p>
      {bySibling && (
        <p className="note small" data-testid="sibling-note">
          This link comes from the family tree: both tables have the same parent. The model's own verdict on this pair alone
          was “{edge.edge_type === "UNRELATED" ? "not related" : "parent and child"}” ({pct(edge.p_related)} chance related).
        </p>
      )}

      {edge.edge_type !== "UNRELATED" && !bySibling && edge.in_graph !== "sibling" && (
        <>
          <h3>Why this direction</h3>
          <p className="why" data-testid="why">
            {edge.why_direction}
            <br />
            <span className="small muted">Direction {directionSourceLabel(edge.direction_source)}.</span>
          </p>
        </>
      )}

      {evidence.length > 0 && (
        <>
          <h3>What the model saw</h3>
          <p className="small muted" style={{ marginBottom: "0.3rem" }}>
            Here A is {edge.a_name} and B is {edge.b_name}.
          </p>
          <ul className="evidence-list" data-testid="evidence-list">
            {evidence.map((x) => (
              <li key={x}>{x}</li>
            ))}
          </ul>
        </>
      )}

      {edge.labels.length > 0 && (
        <p className="small">
          <span className="muted">Changes found: </span>
          {edge.labels.map((l) => l.replace(/_/g, " ").toLowerCase()).join(", ")}
        </p>
      )}

      {cols && (
        <>
          <table className="data" data-testid="columns">
            <caption>
              Column mapping{" "}
              <span className="muted small" style={{ fontWeight: 400 }}>
                ({cols.orientation === "assumed" ? "parent assumed, direction not decided" : "parent to child"})
              </span>
            </caption>
            <thead>
              <tr>
                <th scope="col">Parent column</th>
                <th scope="col">Child column</th>
                <th scope="col">Change</th>
                <th scope="col" className="num">
                  Match
                </th>
              </tr>
            </thead>
            <tbody>
              {cols.pairs.map((m) => (
                <tr key={`${m.parent}->${m.child}`}>
                  <td>
                    <code>{m.parent}</code>
                  </td>
                  <td>
                    <code>{m.child}</code>
                  </td>
                  <td>{transformLabel(m)}</td>
                  <td className="num">{pct(m.score)}</td>
                </tr>
              ))}
              {cols.pairs.length === 0 && (
                <tr>
                  <td colSpan={4} className="muted">
                    No column pairs matched.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          {(cols.new_in_child.length > 0 || cols.dropped_from_parent.length > 0) && (
            <p className="small" style={{ marginTop: "0.5rem" }}>
              {cols.new_in_child.length > 0 && (
                <>
                  <span className="muted">New in the child: </span>
                  {cols.new_in_child.join(", ")}.{" "}
                </>
              )}
              {cols.dropped_from_parent.length > 0 && (
                <>
                  <span className="muted">Dropped from the parent: </span>
                  {cols.dropped_from_parent.join(", ")}.
                </>
              )}
            </p>
          )}
        </>
      )}
      <Feedback edge={edge} />
    </section>
  );
}

const CHOICES: { v: Verdict; label: string }[] = [
  { v: "right", label: "Looks right" },
  { v: "wrong", label: "Looks wrong" },
  { v: "unsure", label: "Not sure" },
];

export function Feedback({ edge }: { edge: EdgeOut }) {
  if (DEMO) return null; // read-only demo: nothing is stored (D-086)
  return <FeedbackButtons edge={edge} />;
}

function FeedbackButtons({ edge }: { edge: EdgeOut }) {
  const [sent, setSent] = useState<Verdict | null>(null);
  const [msg, setMsg] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const send = async (v: Verdict) => {
    setBusy(true);
    try {
      await api.feedback(edge.a, edge.b, v, { edge_type: edge.edge_type, parent: edge.parent });
      setSent(v);
      setMsg("Thanks. Your click was saved on this server: the pair, what was shown and your choice, nothing else.");
    } catch (e) {
      setMsg(e instanceof ApiError ? e.message : "Could not save your feedback.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <fieldset style={{ border: 0, padding: 0, margin: "1rem 0 0" }} data-testid="feedback">
      <legend style={{ fontWeight: 600, marginBottom: "0.4rem" }}>Is this link right?</legend>
      <div className="row">
        {CHOICES.map((c) => (
          <button key={c.v} type="button" aria-pressed={sent === c.v} disabled={busy || sent !== null} onClick={() => void send(c.v)}>
            {c.label}
          </button>
        ))}
      </div>
      <p className="small muted" role="status" aria-live="polite" style={{ marginTop: "0.4rem", minHeight: "1.3em" }}>
        {msg}
      </p>
    </fieldset>
  );
}
