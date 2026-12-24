"""Tests for datasetdna/graph/storage.py and the parts of graph/pipeline.py that need no model."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import pytest

from datasetdna.graph import pipeline as gp
from datasetdna.graph import storage as gst
from datasetdna.graph.schema import Dag, Edge, Families, Family, Graph, Node, ParentLink


def _edge(a: str, b: str, p: float = 0.9) -> Edge:
    return Edge(
        a=a, b=b, p_related=p, edge_type="PARENT_OF", direction="A_IS_PARENT", p_direction=0.8
    )


def _graph() -> Graph:
    dag = Dag(
        nodes=(Node(id="t:1"), Node(id="t:2")),
        parents=(ParentLink(parent="t:1", child="t:2", confidence=0.7, direction_source="model"),),
        undirected=(),
        dropped=(),
        ancestors=(),
    )
    fams = Families(
        families=(Family(id="f:0", members=("t:1", "t:2"), roots=("t:1",), has_clear_root=True),),
        siblings=(),
    )
    return Graph.combine(dag, fams)


def test_edges_are_keyed_by_the_unordered_pair(tmp_path: Path) -> None:
    with gst.GraphStore(tmp_path / "g.sqlite") as store:
        assert store.put_edges([_edge("t:2", "t:1", 0.6), _edge("t:3", "t:1")]) == 2
        store.put_edges([_edge("t:1", "t:2", 0.95)])  # same pair, new verdict
        got = store.edges()
    assert [(e.a, e.b, e.p_related) for e in got] == [("t:1", "t:2", 0.95), ("t:3", "t:1", 0.9)]


def test_edges_survive_reopening_and_can_be_removed_per_table(tmp_path: Path) -> None:
    path = tmp_path / "g.sqlite"
    with gst.GraphStore(path) as store:
        store.put_edges([_edge("t:1", "t:2"), _edge("t:2", "t:3"), _edge("t:4", "t:5")])
    with gst.GraphStore(path) as store:
        assert store.delete_edges_of("t:2") == 2
        assert [(e.a, e.b) for e in store.edges()] == [("t:4", "t:5")]


def test_graphs_are_versioned_and_the_latest_is_served(tmp_path: Path) -> None:
    with gst.GraphStore(tmp_path / "g.sqlite") as store:
        assert store.latest_graph() is None
        g = _graph()
        first = store.save_graph(g)
        g2 = g.model_copy(update={"siblings": ()})
        assert store.save_graph(g2) == first + 1
        assert store.latest_graph() == g2


def test_a_graph_of_another_schema_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "g.sqlite"
    with gst.GraphStore(path) as store:
        store.save_graph(_graph())
    con = sqlite3.connect(path)
    con.execute("UPDATE graphs SET schema_version = '2'")
    con.commit()
    con.close()
    with gst.GraphStore(path) as store, pytest.raises(ValueError, match="schema"):
        store.latest_graph()


def test_export_json_is_stable_and_valid() -> None:
    g = _graph()
    text = gst.export_json(g)
    assert text == gst.export_json(Graph.model_validate_json(text))
    assert json.loads(text)["schema_version"] == "1"


def test_pair_key_sorts_and_refuses_self_pairs() -> None:
    assert gp.pair_key("b", "a") == ("a", "b")
    with pytest.raises(ValueError):
        gp.pair_key("a", "a")


def test_node_from_meta() -> None:
    n = gp.node_from_meta(
        "openml:31",
        {
            "hub": "openml",
            "name": "credit-g",
            "n_rows": 1000,
            "n_cols": 21,
            "upload_date": "2014-04-06T23:21:47",
        },
    )
    assert n == Node(
        id="openml:31",
        hub="openml",
        name="credit-g",
        n_rows=1000,
        n_cols=21,
        upload_date=dt.date(2014, 4, 6),
    )
    bare = gp.node_from_meta("uci:1", {"family": "x"})
    assert (bare.hub, bare.n_rows, bare.upload_date) == ("", None, None)


def test_edges_from_features_checks_lengths() -> None:
    import numpy as np

    with pytest.raises(ValueError):
        gp.edges_from_features(None, [("a", "b")], np.zeros((0, 3)))  # type: ignore[arg-type]
    assert gp.edges_from_features(None, [], np.zeros((0, 3))) == []  # type: ignore[arg-type]
