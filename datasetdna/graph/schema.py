"""The lineage graph's data types: what goes into the graph builder and what comes out.

Graph schema v1 (D-063). These models are the contract between the pipeline, the
owner's `builder.py` and `families.py`, storage and the API. The JSON Schema export
lives in `docs/schemas/graph-v1.json`; a test fails if the models drift from it, so
any change means a new schema version.

Privacy: nothing here holds a cell value. Nodes carry hub metadata (name, size, date);
edges carry probabilities, change labels and evidence sentences built from aggregate
feature values (`datasetdna/models/evidence.py`).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Literal["1"] = "1"

EdgeType = Literal["PARENT_OF", "SIBLING", "UNRELATED"]
Direction = Literal["A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED"]
Label = Literal[
    "EXACT_COPY",
    "ROW_SUBSET",
    "COLUMN_SUBSET",
    "MERGE",
    "RECODE",
    "NUMERIC_TRANSFORM",
    "TARGET_CHANGE",
    "NOISE",
]
DirectionSource = Literal["model", "upload_dates"]
DropReason = Literal["cycle", "transitive"]
SiblingReason = Literal["common_parent", "model_sibling"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Node(_Frozen):
    """One table: hub metadata only."""

    id: str = Field(min_length=1)
    hub: str = ""
    name: str = ""
    n_rows: int | None = Field(default=None, ge=0)
    n_cols: int | None = Field(default=None, ge=0)
    upload_date: dt.date | None = None


class Edge(_Frozen):
    """The model's verdict on one pair of tables, in the order (a, b) it was scored.

    ``p_direction`` is the model's probability that ``a`` is the parent; ``direction``
    is its decision after the abstain threshold (UNDETERMINED in between).
    """

    a: str = Field(min_length=1)
    b: str = Field(min_length=1)
    p_related: float = Field(ge=0.0, le=1.0)
    edge_type: EdgeType
    direction: Direction
    p_direction: float = Field(ge=0.0, le=1.0)
    labels: tuple[Label, ...] = ()
    evidence: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _distinct(self) -> Edge:
        if self.a == self.b:
            raise ValueError("an edge joins two different tables")
        return self


class ParentLink(_Frozen):
    """A directed lineage link kept in the DAG."""

    parent: str
    child: str
    confidence: float = Field(ge=0.0, le=1.0)
    direction_source: DirectionSource
    labels: tuple[Label, ...] = ()
    evidence: tuple[str, ...] = ()


class DroppedLink(_Frozen):
    """A directed link the builder removed, kept as evidence with the reason."""

    parent: str
    child: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: DropReason


class UndirectedLink(_Frozen):
    """Two tables judged related whose direction is unknown. ``a < b``."""

    a: str
    b: str
    p_related: float = Field(ge=0.0, le=1.0)
    edge_type: EdgeType

    @model_validator(mode="after")
    def _ordered(self) -> UndirectedLink:
        if not self.a < self.b:
            raise ValueError(f"need a < b, got {self.a!r}, {self.b!r}")
        return self


class AncestorLink(_Frozen):
    """Propagated confidence that ``ancestor`` lies above ``descendant`` (path length >= 2)."""

    ancestor: str
    descendant: str
    confidence: float = Field(ge=0.0, le=1.0)
    path: tuple[str, ...]


class Dag(_Frozen):
    """What `graph/builder.py` returns."""

    nodes: tuple[Node, ...]
    parents: tuple[ParentLink, ...]
    undirected: tuple[UndirectedLink, ...]
    dropped: tuple[DroppedLink, ...]
    ancestors: tuple[AncestorLink, ...]


class SiblingPair(_Frozen):
    """Two tables that share lineage without one being the other's parent. ``a < b``."""

    a: str
    b: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: SiblingReason

    @model_validator(mode="after")
    def _ordered(self) -> SiblingPair:
        if not self.a < self.b:
            raise ValueError(f"need a < b, got {self.a!r}, {self.b!r}")
        return self


class Family(_Frozen):
    """A connected group of related tables."""

    id: str
    members: tuple[str, ...]
    roots: tuple[str, ...]
    has_clear_root: bool


class Families(_Frozen):
    """What `graph/families.py` returns."""

    families: tuple[Family, ...]
    siblings: tuple[SiblingPair, ...]


class Graph(_Frozen):
    """The whole lineage graph, as exported to JSON for the API and UI."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    nodes: tuple[Node, ...]
    parents: tuple[ParentLink, ...]
    undirected: tuple[UndirectedLink, ...]
    dropped: tuple[DroppedLink, ...]
    ancestors: tuple[AncestorLink, ...]
    families: tuple[Family, ...]
    siblings: tuple[SiblingPair, ...]

    @classmethod
    def combine(cls, dag: Dag, fams: Families) -> Graph:
        return cls(**dag.model_dump(), **fams.model_dump())


def json_schema() -> str:
    """The JSON Schema of `Graph`, as committed in `docs/schemas/graph-v1.json`."""
    return json.dumps(Graph.model_json_schema(), indent=2, sort_keys=True) + "\n"
