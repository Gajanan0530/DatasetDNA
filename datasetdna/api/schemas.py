"""Request and response models of the DatasetDNA API (Pydantic v2).

Privacy: every model here holds metadata (ids, names, sizes, dates, licences), model
probabilities, change labels, evidence sentences built from aggregate statistics, and
column names. None holds a cell value or a sketch hash. ``tests/api/test_privacy.py``
checks the responses themselves.

These models are the API contract: the OpenAPI document (`datasetdna/api/openapi.py`) is
built from their JSON Schema, and the contract tests validate every response against them.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from datasetdna.graph.schema import DirectionSource, EdgeType, Label, SiblingReason

API_VERSION = "1"


class _Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ErrorOut(_Out):
    """Every error response: a stable code and a plain message (no paths, no traces)."""

    code: str
    message: str


class HealthOut(_Out):
    status: Literal["ok"] = "ok"
    api_version: str = API_VERSION
    graph_schema_version: str
    index_tables: int = Field(ge=0)
    graph_build: int | None
    model_loaded: bool


class StatsOut(_Out):
    tables: int = Field(ge=0)
    hubs: dict[str, int]
    pairs_scored: int = Field(ge=0)
    related_pairs: int = Field(ge=0)
    parent_links: int = Field(ge=0)
    families_with_2_or_more: int = Field(ge=0)
    graph_build: int | None
    feedback: int = Field(default=0, ge=0, description="feedback clicks stored")


class DatasetOut(_Out):
    """One indexed table: hub metadata only."""

    id: str
    hub: str
    name: str
    n_rows: int | None
    n_cols: int | None
    upload_date: dt.date | None
    date_year_only: bool
    licence: str
    publishable: bool
    source_url: str
    family_id: str | None


class DatasetListOut(_Out):
    items: list[DatasetOut]
    total: int = Field(ge=0, description="matches before the limit")


class LinkOut(_Out):
    """One relative of a table, seen from that table."""

    id: str
    name: str
    relation: Literal["parent", "child", "sibling", "related"]
    confidence: float = Field(ge=0.0, le=1.0)
    direction_source: DirectionSource | None = None
    sibling_reason: SiblingReason | None = None
    labels: list[Label] = []


class RelativesOut(_Out):
    id: str
    parents: list[LinkOut]
    children: list[LinkOut]
    siblings: list[LinkOut]
    related: list[LinkOut] = Field(description="related, direction unknown")
    checked_not_linked: int = Field(ge=0, description="tables compared and judged unrelated")


class ColumnMatchOut(_Out):
    """One column of the child matched to one column of the parent."""

    child: str
    parent: str
    score: float = Field(ge=0.0, le=1.0)
    transform: str
    step: float | None = None
    factor: float | None = None
    offset: float | None = None
    n_bins: int | None = None


class ColumnMappingOut(_Out):
    child: str
    parent: str
    orientation: Literal["decided", "assumed"] = Field(
        description="assumed when the direction is unknown: b is shown as the child"
    )
    pairs: list[ColumnMatchOut]
    new_in_child: list[str]
    dropped_from_parent: list[str]


class EdgeOut(_Out):
    """The verdict on one pair, its evidence, and why it points the way it does."""

    a: str
    b: str
    a_name: str
    b_name: str
    edge_type: EdgeType
    p_related: float = Field(ge=0.0, le=1.0)
    p_a_is_parent: float = Field(ge=0.0, le=1.0)
    parent: str | None
    child: str | None
    direction_source: Literal["model", "upload_dates", "undetermined"]
    why_direction: str
    in_graph: Literal["parent_link", "dropped", "related", "sibling", "not_linked"]
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    labels: list[Label]
    evidence: list[str]
    columns: ColumnMappingOut | None


class ParentLinkOut(_Out):
    parent: str
    child: str
    confidence: float = Field(ge=0.0, le=1.0)
    direction_source: DirectionSource


class RelatedLinkOut(_Out):
    a: str
    b: str
    p_related: float = Field(ge=0.0, le=1.0)


class SiblingOut(_Out):
    a: str
    b: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: SiblingReason


class FamilyOut(_Out):
    """A family as the Phase 10 tree draws it: members, roots and links."""

    id: str
    members: list[DatasetOut]
    roots: list[str]
    has_clear_root: bool
    parents: list[ParentLinkOut]
    related: list[RelatedLinkOut]
    siblings: list[SiblingOut]


class LookupSketchIn(BaseModel):
    """Path 1 body: a sketch made locally by ``datasetdna fingerprint``."""

    model_config = ConfigDict(extra="forbid")

    format_version: int = Field(default=1, description="sketch format; this server reads 1")
    sketch: dict[str, Any] = Field(description="the sketch written by `datasetdna fingerprint`")


class LookupOut(_Out):
    """Where an uploaded table would sit. Nothing about the upload is kept (D-072)."""

    id: str = Field(description="the upload's placeholder id in this answer")
    source: Literal["sketch", "file"]
    n_rows: int = Field(ge=0)
    n_cols: int = Field(ge=0)
    candidates_checked: int = Field(ge=0)
    relatives: RelativesOut
    edges: list[EdgeOut] = Field(description="the verdicts on the upload's linked pairs")


# --------------------------------------------------------------------------- the map

LinkKind = Literal["parent", "related", "sibling"]


class MapNodeOut(_Out):
    id: str
    name: str
    hub: str
    family_id: str | None
    family_size: int = Field(ge=1)


class MapLinkOut(_Out):
    source: str = Field(description="the parent for parent links, else the smaller id")
    target: str
    kind: LinkKind
    confidence: float = Field(ge=0.0, le=1.0)
    direction_source: DirectionSource | None = None


class GraphOut(_Out):
    """The whole lineage graph after the filters, for the global map."""

    nodes: list[MapNodeOut]
    links: list[MapLinkOut]
    total_nodes: int = Field(ge=0, description="nodes that passed the filters, before the cap")
    truncated: bool


# --------------------------------------------------------------------------- feedback


class FeedbackShownIn(BaseModel):
    """What the page showed when the button was clicked."""

    model_config = ConfigDict(extra="forbid")

    edge_type: EdgeType
    parent: str | None = None


class FeedbackIn(BaseModel):
    """One click on "right link", "wrong link" or "not sure". No free text, by design."""

    model_config = ConfigDict(extra="forbid")

    a: str = Field(min_length=1, max_length=200)
    b: str = Field(min_length=1, max_length=200)
    verdict: Literal["right", "wrong", "unsure"]
    shown: FeedbackShownIn


class FeedbackOut(_Out):
    stored: bool
