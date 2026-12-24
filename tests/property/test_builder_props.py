"""Property tests for datasetdna/graph/builder.py (OWNER). See docs/contracts/builder.md.

networkx is the independent judge here: the tests use it to check reachability and
cycles, whatever the owner's code uses inside.
"""

from __future__ import annotations

import datetime as dt
import itertools
import random

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from datasetdna.graph.schema import Dag, Direction, Edge, EdgeType, Node
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gb = import_owner_module("datasetdna.graph.builder")

TOL = 1e-12
KINDS: tuple[EdgeType, ...] = ("PARENT_OF", "PARENT_OF", "PARENT_OF", "SIBLING", "UNRELATED")
DIRS: tuple[Direction, ...] = ("A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED")


@st.composite
def graphs(draw: st.DrawFn) -> tuple[list[Node], list[Edge]]:
    n = draw(st.integers(0, 7))
    ids = [f"t{i}" for i in range(n)]
    nodes = [
        Node(
            id=i,
            upload_date=draw(
                st.one_of(st.none(), st.dates(dt.date(2015, 1, 1), dt.date(2025, 1, 1)))
            ),
        )
        for i in ids
    ]
    combos = list(itertools.combinations(ids, 2))
    pairs = draw(st.lists(st.sampled_from(combos), unique=True)) if combos else []
    probs = st.floats(0.0, 1.0, allow_nan=False)
    edges = []
    for a, b in pairs:
        if draw(st.booleans()):
            a, b = b, a
        edges.append(
            Edge(
                a=a,
                b=b,
                p_related=draw(probs),
                edge_type=draw(st.sampled_from(KINDS)),
                direction=draw(st.sampled_from(DIRS)),
                p_direction=draw(probs),
            )
        )
    return nodes, edges


def digraph(dag: Dag) -> nx.DiGraph[str]:
    g: nx.DiGraph[str] = nx.DiGraph()
    g.add_nodes_from(n.id for n in dag.nodes)
    g.add_edges_from((p.parent, p.child) for p in dag.parents)
    return g


def flipped(e: Edge) -> Edge:
    swap = {"A_IS_PARENT": "B_IS_PARENT", "B_IS_PARENT": "A_IS_PARENT"}
    return e.model_copy(
        update={
            "a": e.b,
            "b": e.a,
            "direction": swap.get(e.direction, e.direction),
            "p_direction": 1.0 - e.p_direction,
        }
    )


def shape(dag: Dag) -> tuple[object, ...]:
    """The Dag without its confidences (compared separately, within ABS_TOL)."""
    return (
        dag.nodes,
        tuple((p.parent, p.child, p.direction_source) for p in dag.parents),
        tuple((u.a, u.b, u.edge_type) for u in dag.undirected),
        tuple((d.parent, d.child, d.reason) for d in dag.dropped),
        tuple((x.ancestor, x.descendant, x.path) for x in dag.ancestors),
    )


def confidences(dag: Dag) -> list[float]:
    return [
        *(p.confidence for p in dag.parents),
        *(u.p_related for u in dag.undirected),
        *(d.confidence for d in dag.dropped),
        *(x.confidence for x in dag.ancestors),
    ]


@settings(max_examples=300, deadline=None)
@given(graphs())
def test_parents_never_contain_a_cycle(g: tuple[list[Node], list[Edge]]) -> None:
    dag = gb.build_dag(*g)
    assert nx.is_directed_acyclic_graph(digraph(dag))


@settings(max_examples=300, deadline=None)
@given(graphs())
def test_reduction_keeps_reachability_and_is_minimal(g: tuple[list[Node], list[Edge]]) -> None:
    dag = gb.build_dag(*g)
    kept = digraph(dag)
    before = kept.copy()
    before.add_edges_from((d.parent, d.child) for d in dag.dropped if d.reason == "transitive")
    assert nx.is_directed_acyclic_graph(before)
    assert nx.transitive_closure_dag(kept).edges == nx.transitive_closure_dag(before).edges
    assert set(kept.edges) == set(nx.transitive_reduction(before).edges)


@settings(max_examples=300, deadline=None)
@given(graphs(), st.randoms(use_true_random=False))
def test_order_and_orientation_do_not_matter(
    g: tuple[list[Node], list[Edge]], rnd: random.Random
) -> None:
    nodes, edges = g
    base = gb.build_dag(nodes, edges)
    n2, e2 = list(nodes), [flipped(e) if rnd.random() < 0.5 else e for e in edges]
    rnd.shuffle(n2)
    rnd.shuffle(e2)
    other = gb.build_dag(n2, e2)
    assert shape(other) == shape(base)
    assert confidences(other) == pytest.approx(confidences(base), abs=TOL)


@settings(max_examples=300, deadline=None)
@given(graphs())
def test_ancestor_confidence_falls_along_its_path(g: tuple[list[Node], list[Edge]]) -> None:
    dag = gb.build_dag(*g)
    conf = {(p.parent, p.child): p.confidence for p in dag.parents}
    kept = digraph(dag)
    for x in dag.ancestors:
        assert len(x.path) >= 3 and x.path[0] == x.ancestor and x.path[-1] == x.descendant
        steps = list(itertools.pairwise(x.path))
        assert all(s in conf for s in steps)
        prod = 1.0
        for s in steps:
            prod *= conf[s]
            assert x.confidence <= conf[s] + TOL
        assert x.confidence == pytest.approx(prod, abs=TOL)
    # Every pair joined by a path of two or more kept arrows has exactly one ancestor
    # link. The kept arrows are transitively reduced, so a direct arrow u -> w means
    # there is no longer path from u to w.
    want = {(u, w) for u in kept for w in nx.descendants(kept, u) if not kept.has_edge(u, w)}
    assert {(x.ancestor, x.descendant) for x in dag.ancestors} == want


@settings(max_examples=300, deadline=None)
@given(graphs(), st.floats(0.0, 1.0, allow_nan=False))
def test_every_kept_edge_is_accounted_for_once(g: tuple[list[Node], list[Edge]], t: float) -> None:
    nodes, edges = g
    dag = gb.build_dag(nodes, edges, min_related=t)
    kept = {frozenset((e.a, e.b)) for e in edges if e.p_related >= t}
    out = (
        [frozenset((p.parent, p.child)) for p in dag.parents]
        + [frozenset((d.parent, d.child)) for d in dag.dropped]
        + [frozenset((u.a, u.b)) for u in dag.undirected]
    )
    assert sorted(map(sorted, out)) == sorted(map(sorted, kept))
