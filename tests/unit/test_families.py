"""Unit tests for datasetdna/graph/families.py (OWNER). See docs/contracts/families.md."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from datasetdna.graph.schema import Dag, DroppedLink, EdgeType, Node, ParentLink, UndirectedLink
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gf = import_owner_module("datasetdna.graph.families")

TOL = 1e-12


def dag(
    ids: str,
    arrows: Sequence[tuple[str, str, float]] = (),
    links: Sequence[tuple[str, str, EdgeType, float]] = (),
    dropped: Sequence[tuple[str, str]] = (),
) -> Dag:
    return Dag(
        nodes=tuple(Node(id=i) for i in sorted(ids.split())),
        parents=tuple(
            ParentLink(parent=p, child=c, confidence=x, direction_source="model")
            for p, c, x in sorted(arrows)
        ),
        undirected=tuple(
            UndirectedLink(a=a, b=b, p_related=p, edge_type=t) for a, b, t, p in sorted(links)
        ),
        dropped=tuple(
            DroppedLink(parent=p, child=c, confidence=0.5, reason="transitive")
            for p, c in sorted(dropped)
        ),
        ancestors=(),
    )


# --------------------------------------------------------------------------- basics


def test_empty_dag() -> None:
    out = gf.build_families(dag(""))
    assert out.families == () and out.siblings == ()


def test_lone_tables_are_families_of_one() -> None:
    out = gf.build_families(dag("b a"))
    assert [(f.id, f.members, f.roots, f.has_clear_root) for f in out.families] == [
        ("fam:a", ("a",), ("a",), True),
        ("fam:b", ("b",), ("b",), True),
    ]


def test_unknown_id_in_a_link_raises() -> None:
    with pytest.raises(ValueError):
        gf.build_families(dag("a", arrows=[("a", "z", 0.9)]))


# --------------------------------------------------------------------------- families and roots


def test_golden_shape() -> None:
    d = dag(
        "A B D E",
        arrows=[("A", "B", 0.95), ("A", "D", 0.99)],
        links=[("B", "D", "SIBLING", 0.97)],
    )
    out = gf.build_families(d)
    assert [(f.id, f.members, f.roots, f.has_clear_root) for f in out.families] == [
        ("fam:A", ("A", "B", "D"), ("A",), True),
        ("fam:E", ("E",), ("E",), True),
    ]
    (s,) = out.siblings
    assert (s.a, s.b, s.reason) == ("B", "D", "common_parent")
    assert s.confidence == pytest.approx(0.95 * 0.99, abs=TOL)


def test_undirected_links_join_families_but_give_no_clear_root() -> None:
    out = gf.build_families(dag("x y", links=[("x", "y", "PARENT_OF", 0.8)]))
    (f,) = out.families
    assert f.members == ("x", "y") and f.roots == ("x", "y") and not f.has_clear_root


def test_one_root_but_a_member_only_reached_by_an_undirected_link() -> None:
    d = dag("r c u", arrows=[("r", "c", 0.9)], links=[("c", "u", "UNRELATED", 0.6)])
    (f,) = gf.build_families(d).families
    assert f.roots == ("r", "u")
    assert not f.has_clear_root


def test_merge_child_with_two_roots_is_not_clear() -> None:
    d = dag("p1 p2 c", arrows=[("p1", "c", 0.9), ("p2", "c", 0.9)])
    (f,) = gf.build_families(d).families
    assert f.roots == ("p1", "p2") and not f.has_clear_root


def test_deep_chain_has_a_clear_root() -> None:
    d = dag("a b c d", arrows=[("a", "b", 0.9), ("b", "c", 0.9), ("c", "d", 0.9)])
    (f,) = gf.build_families(d).families
    assert f.roots == ("a",) and f.has_clear_root


def test_dropped_links_do_not_join_families() -> None:
    out = gf.build_families(dag("a b", dropped=[("a", "b")]))
    assert [f.members for f in out.families] == [("a",), ("b",)]


def test_family_id_is_the_smallest_member() -> None:
    out = gf.build_families(dag("m z c", arrows=[("z", "m", 0.9), ("m", "c", 0.9)]))
    (f,) = out.families
    assert f.id == "fam:c" and f.roots == ("z",) and f.has_clear_root


def test_families_are_sorted_by_id() -> None:
    out = gf.build_families(dag("q r a b", arrows=[("r", "q", 0.9), ("b", "a", 0.9)]))
    assert [f.id for f in out.families] == ["fam:a", "fam:q"]


# --------------------------------------------------------------------------- siblings


def test_three_children_give_three_sibling_pairs() -> None:
    d = dag("p a b c", arrows=[("p", "a", 0.9), ("p", "b", 0.8), ("p", "c", 0.5)])
    got = {(s.a, s.b): s.confidence for s in gf.build_families(d).siblings}
    assert sorted(got) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert got[("a", "b")] == pytest.approx(0.72, abs=TOL)
    assert got[("b", "c")] == pytest.approx(0.4, abs=TOL)


def test_best_common_parent_counts() -> None:
    d = dag(
        "p q x y",
        arrows=[("p", "x", 0.9), ("p", "y", 0.9), ("q", "x", 0.5), ("q", "y", 0.99)],
    )
    (s,) = gf.build_families(d).siblings
    assert (s.a, s.b) == ("x", "y")
    assert s.confidence == pytest.approx(0.81, abs=TOL)


def test_model_sibling_without_a_common_parent() -> None:
    d = dag("x y", links=[("x", "y", "SIBLING", 0.7)])
    (s,) = gf.build_families(d).siblings
    assert (s.a, s.b, s.reason) == ("x", "y", "model_sibling")
    assert s.confidence == pytest.approx(0.7, abs=TOL)


def test_common_parent_wins_over_a_model_sibling_link() -> None:
    d = dag("p x y", arrows=[("p", "x", 0.9), ("p", "y", 0.9)], links=[("x", "y", "SIBLING", 0.6)])
    (s,) = gf.build_families(d).siblings
    assert s.reason == "common_parent"


@pytest.mark.parametrize("kind", ["PARENT_OF", "UNRELATED"])
def test_other_undirected_links_are_not_siblings(kind: EdgeType) -> None:
    assert gf.build_families(dag("x y", links=[("x", "y", kind, 0.9)])).siblings == ()


def test_grandparent_does_not_make_siblings() -> None:
    d = dag("g p a b", arrows=[("g", "p", 0.9), ("p", "a", 0.9), ("g", "b", 0.9)])
    got = {(s.a, s.b) for s in gf.build_families(d).siblings}
    assert got == {("b", "p")}


def test_siblings_are_sorted() -> None:
    d = dag(
        "p z y q b a",
        arrows=[("p", "z", 0.9), ("p", "y", 0.9), ("q", "b", 0.9), ("q", "a", 0.9)],
    )
    assert [(s.a, s.b) for s in gf.build_families(d).siblings] == [("a", "b"), ("y", "z")]
