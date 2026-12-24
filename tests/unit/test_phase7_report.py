"""Tests for eval/phase7_graph_real_families.py: the comparison logic, on hand-built graphs."""

from __future__ import annotations

from benchmark import real_families as rf
from datasetdna.graph.schema import (
    DroppedLink,
    Family,
    Graph,
    Node,
    ParentLink,
    SiblingPair,
    UndirectedLink,
)
from eval import phase7_graph_real_families as p7

SRC = "a quoted source sentence"


def graph() -> Graph:
    ids = ["a", "b", "c", "d", "e", "x", "y", "z"]
    return Graph(
        nodes=tuple(Node(id=i) for i in ids),
        parents=(
            ParentLink(parent="a", child="b", confidence=0.9, direction_source="model"),
            ParentLink(parent="b", child="c", confidence=0.8, direction_source="upload_dates"),
            ParentLink(parent="x", child="e", confidence=0.7, direction_source="model"),
        ),
        undirected=(UndirectedLink(a="d", b="e", p_related=0.6, edge_type="PARENT_OF"),),
        dropped=(DroppedLink(parent="a", child="c", confidence=0.5, reason="transitive"),),
        ancestors=(),
        families=(
            Family(id="fam:a", members=("a", "b", "c"), roots=("a",), has_clear_root=True),
            Family(id="fam:d", members=("d", "e", "x"), roots=("d", "x"), has_clear_root=False),
            Family(id="fam:y", members=("y",), roots=("y",), has_clear_root=True),
            Family(id="fam:z", members=("z",), roots=("z",), has_clear_root=True),
        ),
        siblings=(SiblingPair(a="y", b="z", confidence=0.6, reason="model_sibling"),),
    )


def fams() -> rf.RealFamilies:
    def d(p: str, c: str) -> rf.Derivation:
        return rf.Derivation(parent=p, child=c, source=SRC)

    # model_construct skips the member-id check (ids like "openml:31"); short ids read better here
    return rf.RealFamilies.model_construct(
        version=1,
        families=[
            rf.Family.model_construct(
                id="abc",
                evidence=["same_name"],
                members=["a", "b", "c"],
                derivations=[d("a", "b"), d("c", "b"), d("a", "c")],
            ),
            rf.Family.model_construct(
                id="de", evidence=["same_name"], members=["d", "e"], derivations=[d("e", "d")]
            ),
            rf.Family.model_construct(
                id="yz", evidence=["same_name"], members=["y", "z"], derivations=[d("y", "z")]
            ),
        ],
    )


def test_family_outcomes() -> None:
    out = p7.family_outcomes(fams(), graph())
    assert out["per_family"]["abc"] == {
        "members": 3,
        "graph_families": 1,
        "whole": True,
        "other_tables_joined": 0,
    }
    assert out["per_family"]["de"]["other_tables_joined"] == 1  # x joined
    assert out["per_family"]["yz"]["graph_families"] == 2
    assert (out["whole"], out["whole_and_alone"], out["split"]) == (2, 1, 1)


def test_step_outcomes() -> None:
    g = graph()
    assert p7.step_outcome(g, "a", "b") == "arrow"
    assert p7.step_outcome(g, "c", "b") == "reversed"
    assert p7.step_outcome(g, "a", "c") == "path"
    assert p7.step_outcome(g, "c", "a") == "reversed_path"
    assert p7.step_outcome(g, "e", "d") == "undirected"
    assert p7.step_outcome(g, "d", "x") == "same_family"
    assert p7.step_outcome(g, "y", "z") == "missing"
    out = p7.derivation_outcomes(fams(), g)
    assert out["n"] == 5
    assert out["counts"] == {
        "arrow": 1,
        "path": 1,
        "reversed": 1,
        "reversed_path": 0,
        "undirected": 1,
        "same_family": 0,
        "missing": 1,
    }


def test_graph_shape() -> None:
    s = p7.graph_shape(graph())
    assert s["families_with_2_or_more"] == 2 and s["clear_roots_among_them"] == 1
    assert s["family_sizes"] == {"1": 2, "3": 2}
    assert s["arrows_by_direction_source"] == {"model": 2, "upload_dates": 1}
    assert s["dropped"] == {"transitive": 1} and s["siblings"] == {"model_sibling": 1}


def test_edge_from_prediction_keeps_labels_only_for_parent_links() -> None:
    rec = {
        "a": "t:1",
        "b": "t:2",
        "edge": "PARENT_OF",
        "direction": "UNDETERMINED",
        "p_a_is_parent": 0.55,
        "p_related": 0.9,
        "labels": {"ROW_SUBSET": 0.9, "NOISE": 0.7, "MERGE": 0.1},
    }
    e = p7.edge_from_prediction(rec)
    assert e.labels == ("ROW_SUBSET", "NOISE")  # LABELS order, threshold 0.5
    assert e.p_direction == 0.55
    assert p7.edge_from_prediction({**rec, "edge": "SIBLING"}).labels == ()


def test_nodes_take_dates_only_when_given() -> None:
    from eval.phase6_sketch import TableInfo

    info = TableInfo(
        id="openml:1",
        hub="openml",
        name="x",
        licence="CC0",
        publishable=True,
        source_url="",
        status="ok",
        reason="",
        n_rows=10,
        n_cols=2,
        sha256="",
        family=None,
        base_split=None,
        source_rows=None,
    )
    skipped = TableInfo(**{**info.__dict__, "id": "openml:2", "status": "skipped"})
    tables = {"openml:1": info, "openml:2": skipped}
    (n,) = p7.nodes_from_tables(tables, None)
    assert n.upload_date is None and n.n_rows == 10
    (n,) = p7.nodes_from_tables(tables, {"openml:1": "2014-04-06T23:21:47"})
    assert str(n.upload_date) == "2014-04-06"
