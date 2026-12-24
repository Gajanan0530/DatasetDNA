"""Unit tests for datasetdna/graph/builder.py (OWNER). See docs/contracts/builder.md."""

from __future__ import annotations

import datetime as dt

import pytest

from datasetdna.graph.schema import Dag, Edge, Node
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gb = import_owner_module("datasetdna.graph.builder")

TOL = 1e-12


def node(i: str, year: int | None = None) -> Node:
    return Node(id=i, upload_date=None if year is None else dt.date(year, 6, 1))


def edge(
    a: str,
    b: str,
    p: float = 0.9,
    kind: str = "PARENT_OF",
    direction: str = "A_IS_PARENT",
    q: float = 0.8,
    labels: tuple[str, ...] = (),
    evidence: tuple[str, ...] = (),
) -> Edge:
    return Edge.model_validate(
        {
            "a": a,
            "b": b,
            "p_related": p,
            "edge_type": kind,
            "direction": direction,
            "p_direction": q,
            "labels": labels,
            "evidence": evidence,
        }
    )


def arrows(dag: Dag) -> list[tuple[str, str]]:
    return [(p.parent, p.child) for p in dag.parents]


def nodes(*ids: str) -> list[Node]:
    return [node(i) for i in ids]


# --------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert gb.MIN_RELATED == 0.5
    assert gb.ABS_TOL == 1e-12


# --------------------------------------------------------------------------- input checks


def test_duplicate_node_ids_raise() -> None:
    with pytest.raises(ValueError):
        gb.build_dag([node("a"), node("a")], [])


def test_edge_to_unknown_node_raises() -> None:
    with pytest.raises(ValueError):
        gb.build_dag(nodes("a"), [edge("a", "z")])


@pytest.mark.parametrize("second", [("a", "b"), ("b", "a")])
def test_same_pair_twice_raises(second: tuple[str, str]) -> None:
    with pytest.raises(ValueError):
        gb.build_dag(nodes("a", "b"), [edge("a", "b"), edge(*second)])


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_min_related_out_of_range_raises(bad: float) -> None:
    with pytest.raises(ValueError):
        gb.build_dag(nodes("a", "b"), [edge("a", "b")], min_related=bad)


def test_inputs_are_not_changed() -> None:
    ns, es = nodes("a", "b"), [edge("a", "b")]
    before = (list(ns), list(es))
    gb.build_dag(ns, es)
    assert (ns, es) == before


# --------------------------------------------------------------------------- empty and keep


def test_empty_input() -> None:
    dag = gb.build_dag([], [])
    assert dag == Dag(nodes=(), parents=(), undirected=(), dropped=(), ancestors=())


def test_lone_nodes_are_kept_and_sorted() -> None:
    dag = gb.build_dag(nodes("c", "a", "b"), [])
    assert [n.id for n in dag.nodes] == ["a", "b", "c"]
    assert dag.parents == dag.undirected == dag.dropped == dag.ancestors == ()


def test_keep_threshold_is_inclusive_and_drops_leave_no_trace() -> None:
    es = [edge("a", "b", p=0.5), edge("b", "c", p=0.4999)]
    dag = gb.build_dag(nodes("a", "b", "c"), es)
    assert arrows(dag) == [("a", "b")]
    assert dag.undirected == dag.dropped == ()


def test_min_related_parameter() -> None:
    dag = gb.build_dag(nodes("a", "b"), [edge("a", "b", p=0.6)], min_related=0.7)
    assert dag.parents == ()


# --------------------------------------------------------------------------- classify


def test_model_direction_a_is_parent() -> None:
    e = edge("a", "b", p=0.9, q=0.8, labels=("ROW_SUBSET",), evidence=("why",))
    (link,) = gb.build_dag(nodes("a", "b"), [e]).parents
    assert (link.parent, link.child, link.direction_source) == ("a", "b", "model")
    assert link.confidence == pytest.approx(0.72, abs=TOL)
    assert link.labels == ("ROW_SUBSET",)
    assert link.evidence == ("why",)


def test_model_direction_b_is_parent() -> None:
    e = edge("a", "b", p=0.9, direction="B_IS_PARENT", q=0.25)
    (link,) = gb.build_dag(nodes("a", "b"), [e]).parents
    assert (link.parent, link.child) == ("b", "a")
    assert link.confidence == pytest.approx(0.9 * 0.75, abs=TOL)


def test_undetermined_uses_upload_dates_older_is_parent() -> None:
    e = edge("a", "b", p=0.8, direction="UNDETERMINED", q=0.55)
    (link,) = gb.build_dag([node("a", 2022), node("b", 2019)], [e]).parents
    assert (link.parent, link.child, link.direction_source) == ("b", "a", "upload_dates")
    assert link.confidence == pytest.approx(0.8 * 0.45, abs=TOL)


@pytest.mark.parametrize("years", [(None, 2019), (2019, None), (None, None), (2019, 2019)])
def test_undetermined_without_usable_dates_stays_undirected(
    years: tuple[int | None, int | None],
) -> None:
    e = edge("b", "a", p=0.8, direction="UNDETERMINED", q=0.55)
    dag = gb.build_dag([node("a", years[0]), node("b", years[1])], [e])
    assert dag.parents == ()
    (u,) = dag.undirected
    assert (u.a, u.b, u.edge_type) == ("a", "b", "PARENT_OF")
    assert u.p_related == pytest.approx(0.8, abs=TOL)


def test_same_year_different_day_counts_as_different_dates() -> None:
    e = edge("a", "b", direction="UNDETERMINED", q=0.5)
    ns = [
        Node(id="a", upload_date=dt.date(2020, 3, 1)),
        Node(id="b", upload_date=dt.date(2020, 2, 1)),
    ]
    assert arrows(gb.build_dag(ns, [e])) == [("b", "a")]


@pytest.mark.parametrize("kind", ["SIBLING", "UNRELATED"])
def test_sibling_and_unrelated_edges_are_undirected(kind: str) -> None:
    e = edge("b", "a", p=0.7, kind=kind, direction="A_IS_PARENT", q=0.99)
    dag = gb.build_dag([node("a", 2019), node("b", 2022)], [e])
    assert dag.parents == ()
    (u,) = dag.undirected
    assert (u.a, u.b, u.edge_type) == ("a", "b", kind)


# --------------------------------------------------------------------------- cycles


def test_three_cycle_drops_the_weakest_arrow() -> None:
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.8),
        edge("c", "a", p=1.0, q=0.7),
    ]
    dag = gb.build_dag(nodes("a", "b", "c"), es)
    assert arrows(dag) == [("a", "b"), ("b", "c")]
    (d,) = dag.dropped
    assert (d.parent, d.child, d.reason) == ("c", "a", "cycle")
    assert d.confidence == pytest.approx(0.7, abs=TOL)


def test_cycle_tie_drops_the_smallest_parent_child() -> None:
    es = [edge("a", "b", p=1.0, q=0.8), edge("b", "c", p=1.0, q=0.8), edge("c", "a", p=1.0, q=0.8)]
    dag = gb.build_dag(nodes("a", "b", "c"), es)
    assert [(d.parent, d.child) for d in dag.dropped] == [("a", "b")]
    assert arrows(dag) == [("b", "c"), ("c", "a")]


def test_weakest_arrow_is_chosen_across_the_whole_cycle_set() -> None:
    # Two cycles, a->b->c->a and b->c->d->b, share b->c, the weakest arrow on any cycle.
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.6),
        edge("c", "a", p=1.0, q=0.9),
        edge("c", "d", p=1.0, q=0.9),
        edge("d", "b", p=1.0, q=0.9),
    ]
    dag = gb.build_dag(nodes("a", "b", "c", "d"), es)
    assert [(d.parent, d.child, d.reason) for d in dag.dropped] == [("b", "c", "cycle")]
    assert arrows(dag) == [("a", "b"), ("c", "a"), ("c", "d"), ("d", "b")]


def test_arrows_outside_cycles_are_never_dropped_for_cycles() -> None:
    # c->d is weaker than every cycle arrow, but lies on no cycle.
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.9),
        edge("c", "a", p=1.0, q=0.8),
        edge("c", "d", p=1.0, q=0.55),
    ]
    dag = gb.build_dag(nodes("a", "b", "c", "d"), es)
    assert [(d.parent, d.child, d.reason) for d in dag.dropped] == [("c", "a", "cycle")]
    assert ("c", "d") in arrows(dag)


# --------------------------------------------------------------------------- transitive reduction


def test_transitive_arrow_is_dropped_and_kept_as_evidence() -> None:
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.9),
        edge("a", "c", p=1.0, q=0.95),
    ]
    dag = gb.build_dag(nodes("a", "b", "c"), es)
    assert arrows(dag) == [("a", "b"), ("b", "c")]
    (d,) = dag.dropped
    assert (d.parent, d.child, d.reason) == ("a", "c", "transitive")
    assert d.confidence == pytest.approx(0.95, abs=TOL)


def test_merge_child_keeps_both_parents() -> None:
    es = [edge("p1", "c"), edge("p2", "c")]
    dag = gb.build_dag(nodes("p1", "p2", "c"), es)
    assert arrows(dag) == [("p1", "c"), ("p2", "c")]
    assert dag.dropped == ()


def test_cycles_are_broken_before_the_reduction() -> None:
    # a->b->c->d->a is a cycle (d->a weakest); a->c lies inside it too.
    # Once d->a goes, a->c is transitive (a->b->c).
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.9),
        edge("c", "d", p=1.0, q=0.9),
        edge("d", "a", p=1.0, q=0.5),
        edge("a", "c", p=1.0, q=0.9),
    ]
    dag = gb.build_dag(nodes("a", "b", "c", "d"), es)
    assert [(d.parent, d.child, d.reason) for d in dag.dropped] == [
        ("a", "c", "transitive"),
        ("d", "a", "cycle"),
    ]
    assert arrows(dag) == [("a", "b"), ("b", "c"), ("c", "d")]


# --------------------------------------------------------------------------- ancestors


def test_ancestor_link_uses_the_best_path() -> None:
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "d", p=1.0, q=0.9),
        edge("a", "c", p=1.0, q=0.6),
        edge("c", "d", p=1.0, q=0.99),
    ]
    dag = gb.build_dag(nodes("a", "b", "c", "d"), es)
    (anc,) = dag.ancestors
    assert (anc.ancestor, anc.descendant) == ("a", "d")
    assert anc.confidence == pytest.approx(0.81, abs=TOL)
    assert anc.path == ("a", "b", "d")


def test_ancestor_tie_takes_the_smallest_path() -> None:
    es = [
        edge("a", "c", p=1.0, q=0.9),
        edge("c", "d", p=1.0, q=0.9),
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "d", p=1.0, q=0.9),
    ]
    (anc,) = gb.build_dag(nodes("a", "b", "c", "d"), es).ancestors
    assert anc.path == ("a", "b", "d")


def test_direct_arrows_are_not_ancestor_links_and_chains_give_all_pairs() -> None:
    es = [edge("a", "b", p=1.0, q=0.9), edge("b", "c", p=1.0, q=0.8), edge("c", "d")]
    dag = gb.build_dag(nodes("a", "b", "c", "d"), es)
    got = {(x.ancestor, x.descendant): x for x in dag.ancestors}
    assert sorted(got) == [("a", "c"), ("a", "d"), ("b", "d")]
    assert got[("a", "c")].confidence == pytest.approx(0.9 * 0.8, abs=TOL)
    assert got[("a", "d")].path == ("a", "b", "c", "d")
    assert got[("a", "d")].confidence == pytest.approx(0.9 * 0.8 * 0.72, abs=TOL)


def test_ancestors_follow_kept_arrows_only() -> None:
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.9),
        edge("c", "a", p=1.0, q=0.1, direction="A_IS_PARENT"),  # weakest: dropped (cycle)
    ]
    dag = gb.build_dag(nodes("a", "b", "c"), es)
    assert [(x.ancestor, x.descendant) for x in dag.ancestors] == [("a", "c")]


# --------------------------------------------------------------------------- output order


def test_outputs_are_sorted() -> None:
    es = [
        edge("z", "y"),
        edge("m", "n", kind="SIBLING"),
        edge("b", "a", kind="UNRELATED", p=0.6),
        edge("c", "d"),
    ]
    dag = gb.build_dag(nodes("z", "y", "n", "m", "d", "c", "b", "a"), es)
    assert [n.id for n in dag.nodes] == sorted(n.id for n in dag.nodes)
    assert arrows(dag) == [("c", "d"), ("z", "y")]
    assert [(u.a, u.b) for u in dag.undirected] == [("a", "b"), ("m", "n")]


def test_every_kept_edge_is_accounted_for_once() -> None:
    es = [
        edge("a", "b", p=1.0, q=0.9),
        edge("b", "c", p=1.0, q=0.9),
        edge("a", "c", p=1.0, q=0.9),
        edge("c", "d", kind="SIBLING"),
        edge("d", "e", direction="UNDETERMINED", q=0.5),
        edge("e", "f", p=0.1),
    ]
    dag = gb.build_dag(nodes("a", "b", "c", "d", "e", "f"), es)
    assert len(dag.parents) + len(dag.dropped) + len(dag.undirected) == 5
