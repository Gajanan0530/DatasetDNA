"""Tests for the graph schema v1 (datasetdna/graph/schema.py, D-063)."""

from __future__ import annotations

import datetime as dt
import typing
from pathlib import Path

import pytest
from pydantic import ValidationError

from datasetdna.graph import schema as gs
from datasetdna.models import direction as dirm
from datasetdna.models import relation as rel

ROOT = Path(__file__).resolve().parents[2]


def test_committed_json_schema_matches_the_models() -> None:
    """A change to the models needs a new schema version, not a silent edit."""
    committed = (ROOT / "docs" / "schemas" / f"graph-v{gs.SCHEMA_VERSION}.json").read_text(
        encoding="utf-8"
    )
    assert gs.json_schema() == committed


def test_literals_match_the_models_vocabularies() -> None:
    assert typing.get_args(gs.EdgeType) == rel.EDGE_TYPES
    assert typing.get_args(gs.Label) == rel.LABELS
    assert typing.get_args(gs.Direction) == dirm.DIRECTIONS


def _edge(**kw: object) -> gs.Edge:
    base: dict[str, object] = {
        "a": "t:1",
        "b": "t:2",
        "p_related": 0.9,
        "edge_type": "PARENT_OF",
        "direction": "A_IS_PARENT",
        "p_direction": 0.8,
    }
    return gs.Edge.model_validate({**base, **kw})


def test_edge_validation() -> None:
    assert _edge().labels == ()
    with pytest.raises(ValidationError):
        _edge(b="t:1")
    with pytest.raises(ValidationError):
        _edge(p_related=1.2)
    with pytest.raises(ValidationError):
        _edge(edge_type="COUSIN")
    with pytest.raises(ValidationError):
        _edge(labels=("SHUFFLE",))
    with pytest.raises(ValidationError):
        _edge(extra_field=1)


def test_models_are_frozen() -> None:
    e = _edge()
    with pytest.raises(ValidationError):
        e.p_related = 0.1


def test_graph_round_trips_through_json() -> None:
    node = gs.Node(id="t:1", hub="openml", name="x", upload_date=dt.date(2019, 1, 1))
    dag = gs.Dag(
        nodes=(node, gs.Node(id="t:2")),
        parents=(
            gs.ParentLink(parent="t:1", child="t:2", confidence=0.7, direction_source="model"),
        ),
        undirected=(),
        dropped=(),
        ancestors=(),
    )
    fams = gs.Families(
        families=(
            gs.Family(id="f:0", members=("t:1", "t:2"), roots=("t:1",), has_clear_root=True),
        ),
        siblings=(),
    )
    g = gs.Graph.combine(dag, fams)
    assert g.schema_version == "1"
    assert gs.Graph.model_validate_json(g.model_dump_json()) == g


@pytest.mark.parametrize(("a", "b"), [("y", "x"), ("x", "x")])
def test_unordered_pairs_must_be_sorted(a: str, b: str) -> None:
    with pytest.raises(ValidationError, match="a < b"):
        gs.UndirectedLink(a=a, b=b, p_related=0.7, edge_type="SIBLING")
    with pytest.raises(ValidationError, match="a < b"):
        gs.SiblingPair(a=a, b=b, confidence=0.7, reason="model_sibling")
