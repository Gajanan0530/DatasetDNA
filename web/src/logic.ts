// Pure rules the pages share: the low-confidence state, labels, and turning API answers
// into one graph shape that the tree, the map and their table views all draw from.

import type {
  ColumnMatchOut,
  DirectionSource,
  FamilyOut,
  GraphOut,
  LinkKind,
  LinkOut,
  LookupOut,
  RelativesOut,
} from "./types";

/** Below this, a link is shown as "low confidence" (D-074). It only changes how a link
 * looks; the model and the graph are untouched. */
export const LOW_CONFIDENCE = 0.6;

export function isLow(confidence: number | null | undefined): boolean {
  return typeof confidence === "number" && confidence < LOW_CONFIDENCE;
}

export function pct(x: number): string {
  return `${Math.round(x * 100)}%`;
}

export function fmtInt(n: number | null | undefined): string {
  return typeof n === "number" ? n.toLocaleString("en-US") : "unknown";
}

export interface GNode {
  id: string;
  label: string;
  hub: string;
  focus: boolean;
  upload: boolean;
}

export interface GLink {
  id: string;
  source: string;
  target: string;
  kind: LinkKind;
  confidence: number;
  low: boolean;
  directionSource: DirectionSource | null;
}

export interface GraphData {
  nodes: GNode[];
  links: GLink[];
}

export function pairId(a: string, b: string): string {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

function link(source: string, target: string, kind: LinkKind, confidence: number, ds: DirectionSource | null = null): GLink {
  return { id: pairId(source, target), source, target, kind, confidence, low: isLow(confidence), directionSource: ds };
}

function hubOf(id: string): string {
  const i = id.indexOf(":");
  return i > 0 ? id.slice(0, i) : "";
}

export function familyGraph(fam: FamilyOut, focus: string): GraphData {
  const nodes: GNode[] = fam.members.map((m) => ({
    id: m.id,
    label: m.name || m.id,
    hub: m.hub,
    focus: m.id === focus,
    upload: false,
  }));
  const links = [
    ...fam.parents.map((p) => link(p.parent, p.child, "parent", p.confidence, p.direction_source)),
    ...fam.related.map((r) => link(r.a, r.b, "related", r.p_related)),
    ...fam.siblings.map((s) => link(s.a, s.b, "sibling", s.confidence)),
  ];
  return { nodes, links: dedupe(links) };
}

/** A one-table neighbourhood: the table, its relatives, and the links to them. */
export function neighbourhood(rel: RelativesOut, focusLabel: string, upload = false): GraphData {
  const nodes = new Map<string, GNode>();
  nodes.set(rel.id, { id: rel.id, label: focusLabel, hub: hubOf(rel.id), focus: true, upload });
  const links: GLink[] = [];
  const add = (x: LinkOut, l: GLink) => {
    if (!nodes.has(x.id)) nodes.set(x.id, { id: x.id, label: x.name || x.id, hub: hubOf(x.id), focus: false, upload: false });
    links.push(l);
  };
  rel.parents.forEach((x) => add(x, link(x.id, rel.id, "parent", x.confidence, x.direction_source)));
  rel.children.forEach((x) => add(x, link(rel.id, x.id, "parent", x.confidence, x.direction_source)));
  rel.siblings.forEach((x) => add(x, link(rel.id, x.id, "sibling", x.confidence)));
  rel.related.forEach((x) => add(x, link(rel.id, x.id, "related", x.confidence)));
  return { nodes: [...nodes.values()], links: dedupe(links) };
}

export function lookupGraph(lk: LookupOut): GraphData {
  return neighbourhood(lk.relatives, "Your table", true);
}

export function mapGraph(g: GraphOut): GraphData {
  return {
    nodes: g.nodes.map((n) => ({ id: n.id, label: n.name || n.id, hub: n.hub, focus: false, upload: false })),
    links: dedupe(g.links.map((l) => link(l.source, l.target, l.kind, l.confidence, l.direction_source))),
  };
}

const RANK: Record<LinkKind, number> = { parent: 0, sibling: 1, related: 2 };

/** One link per pair, the most specific: parent, then sibling, then related. */
function dedupe(links: GLink[]): GLink[] {
  const seen = new Map<string, GLink>();
  for (const l of links) {
    const prev = seen.get(l.id);
    if (!prev || RANK[l.kind] < RANK[prev.kind]) seen.set(l.id, l);
  }
  return [...seen.values()];
}

export const KIND_LABEL: Record<LinkKind, string> = {
  parent: "Parent of",
  related: "Related, direction unknown",
  sibling: "Sibling",
};

export const RELATION_LABEL: Record<LinkOut["relation"], string> = {
  parent: "Parent",
  child: "Child",
  sibling: "Sibling",
  related: "Related",
};

/** Every relative in one list (the tree's keyboard and screen-reader alternative). */
export function flatRelatives(rel: RelativesOut): LinkOut[] {
  return [...rel.parents, ...rel.children, ...rel.siblings, ...rel.related];
}

export function transformLabel(m: ColumnMatchOut): string {
  const n = (x: number) => x.toLocaleString("en-US", { maximumSignificantDigits: 6 });
  switch (m.transform) {
    case "exact":
      return "same values";
    case "rounded":
      return m.step != null ? `rounded to ${n(m.step)}` : "rounded";
    case "scaled":
      if (m.factor != null && m.offset != null && m.offset !== 0) return `× ${n(m.factor)} + ${n(m.offset)}`;
      return m.factor != null ? `× ${n(m.factor)}` : "rescaled";
    case "binned":
      return m.n_bins != null ? `binned into ${m.n_bins}` : "binned";
    case "recoded":
      return "categories renamed";
    default:
      return "changed, kind unknown";
  }
}

export function directionSourceLabel(ds: DirectionSource | "undetermined" | null): string {
  if (ds === "model") return "from the model";
  if (ds === "upload_dates") return "from upload dates (tie-break)";
  return "undetermined";
}
