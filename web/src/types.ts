// The API's response models, mirrored from datasetdna/api/schemas.py.
// A contract test on the Python side checks every response against those models; the
// Playwright tests check the UI reads them. Keep the two in step.

export type EdgeType = "PARENT_OF" | "SIBLING" | "UNRELATED";
export type DirectionSource = "model" | "upload_dates";
export type SiblingReason = "common_parent" | "model_sibling";
export type LinkKind = "parent" | "related" | "sibling";

export interface ErrorOut {
  code: string;
  message: string;
}

export interface HealthOut {
  status: "ok";
  api_version: string;
  graph_schema_version: string;
  index_tables: number;
  graph_build: number | null;
  model_loaded: boolean;
}

export interface StatsOut {
  tables: number;
  hubs: Record<string, number>;
  pairs_scored: number;
  related_pairs: number;
  parent_links: number;
  families_with_2_or_more: number;
  graph_build: number | null;
  feedback: number;
}

export interface DatasetOut {
  id: string;
  hub: string;
  name: string;
  n_rows: number | null;
  n_cols: number | null;
  upload_date: string | null;
  date_year_only: boolean;
  licence: string;
  publishable: boolean;
  source_url: string;
  family_id: string | null;
}

export interface DatasetListOut {
  items: DatasetOut[];
  total: number;
}

export interface LinkOut {
  id: string;
  name: string;
  relation: "parent" | "child" | "sibling" | "related";
  confidence: number;
  direction_source: DirectionSource | null;
  sibling_reason: SiblingReason | null;
  labels: string[];
}

export interface RelativesOut {
  id: string;
  parents: LinkOut[];
  children: LinkOut[];
  siblings: LinkOut[];
  related: LinkOut[];
  checked_not_linked: number;
}

export interface ColumnMatchOut {
  child: string;
  parent: string;
  score: number;
  transform: string;
  step: number | null;
  factor: number | null;
  offset: number | null;
  n_bins: number | null;
}

export interface ColumnMappingOut {
  child: string;
  parent: string;
  orientation: "decided" | "assumed";
  pairs: ColumnMatchOut[];
  new_in_child: string[];
  dropped_from_parent: string[];
}

export interface EdgeOut {
  a: string;
  b: string;
  a_name: string;
  b_name: string;
  edge_type: EdgeType;
  p_related: number;
  p_a_is_parent: number;
  parent: string | null;
  child: string | null;
  direction_source: "model" | "upload_dates" | "undetermined";
  why_direction: string;
  in_graph: "parent_link" | "dropped" | "related" | "sibling" | "not_linked";
  confidence: number | null;
  labels: string[];
  evidence: string[];
  columns: ColumnMappingOut | null;
}

export interface ParentLinkOut {
  parent: string;
  child: string;
  confidence: number;
  direction_source: DirectionSource;
}

export interface RelatedLinkOut {
  a: string;
  b: string;
  p_related: number;
}

export interface SiblingOut {
  a: string;
  b: string;
  confidence: number;
  reason: SiblingReason;
}

export interface FamilyOut {
  id: string;
  members: DatasetOut[];
  roots: string[];
  has_clear_root: boolean;
  parents: ParentLinkOut[];
  related: RelatedLinkOut[];
  siblings: SiblingOut[];
}

export interface LookupOut {
  id: string;
  source: "sketch" | "file";
  n_rows: number;
  n_cols: number;
  candidates_checked: number;
  relatives: RelativesOut;
  edges: EdgeOut[];
}

export interface MapNodeOut {
  id: string;
  name: string;
  hub: string;
  family_id: string | null;
  family_size: number;
}

export interface MapLinkOut {
  source: string;
  target: string;
  kind: LinkKind;
  confidence: number;
  direction_source: DirectionSource | null;
}

export interface GraphOut {
  nodes: MapNodeOut[];
  links: MapLinkOut[];
  total_nodes: number;
  truncated: boolean;
}

export type Verdict = "right" | "wrong" | "unsure";
