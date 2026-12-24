"""Property tests for datasetdna/graph/families.py (OWNER). See docs/contracts/families.md.

The random DAGs are reduced with networkx first, as `build_dag` output would be.
"""

from __future__ import annotations

import itertools
import random

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from datasetdna.graph.schema import Dag, EdgeType, Node, ParentLink, UndirectedLink
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gf = import_owner_module("datasetdna.graph.families")

KINDS: tuple[EdgeType, ...] = ("PARENT_OF", "SIBLING", "UNRELATED")


@st.composite
def dags(draw: st.DrawFn) -> Dag:
    n = draw(st.integers(0, 8))
    ids = [f"t{i}" for i in range(n)]
    combos = list(itertools.combinations(ids, 2))  # i < j: arrows go "down", so no cycles
    chosen = draw(st.lists(st.sampled_from(combos), unique=True)) if combos else []
    g: nx.DiGraph[str] = nx.DiGraph()
    g.add_nodes_from(ids)
    links = []
    for a, b in chosen:
        if draw(st.booleans()):
            g.add_edge(a, b)
        else:
            links.append((a, b))
    red = nx.transitive_reduction(g)
    conf = st.floats(0.01, 1.0, allow_nan=False)
    return Dag(
        nodes=tuple(Node(id=i) for i in ids),
        parents=tuple(
            ParentLink(parent=u, child=v, confidence=draw(conf), direction_source="model")
            for u, v in sorted(red.edges)
        ),
        undirected=tuple(
            UndirectedLink(a=a, b=b, p_related=draw(conf), edge_type=draw(st.sampled_from(KINDS)))
            for a, b in links
        ),
        dropped=(),
        ancestors=(),
    )


def link_graph(d: Dag) -> nx.Graph[str]:
    g: nx.Graph[str] = nx.Graph()
    g.add_nodes_from(n.id for n in d.nodes)
    g.add_edges_from((p.parent, p.child) for p in d.parents)
    g.add_edges_from((u.a, u.b) for u in d.undirected)
    return g


@settings(max_examples=300, deadline=None)
@given(dags())
def test_families_partition_the_nodes_into_components(d: Dag) -> None:
    out = gf.build_families(d)
    members = [m for f in out.families for m in f.members]
    assert sorted(members) == sorted(n.id for n in d.nodes)
    want = sorted(tuple(sorted(c)) for c in nx.connected_components(link_graph(d)))
    assert sorted(f.members for f in out.families) == want


@settings(max_examples=300, deadline=None)
@given(dags())
def test_roots_have_no_parent_and_every_family_has_one(d: Dag) -> None:
    children = {p.child for p in d.parents}
    for f in gf.build_families(d).families:
        assert f.roots
        assert set(f.roots) <= set(f.members)
        assert not set(f.roots) & children
        assert set(f.members) - set(f.roots) <= children


@settings(max_examples=300, deadline=None)
@given(dags())
def test_clear_root_means_one_root_reaching_everyone(d: Dag) -> None:
    g: nx.DiGraph[str] = nx.DiGraph()
    g.add_nodes_from(n.id for n in d.nodes)
    g.add_edges_from((p.parent, p.child) for p in d.parents)
    for f in gf.build_families(d).families:
        want = len(f.roots) == 1 and set(f.members) == {f.roots[0], *nx.descendants(g, f.roots[0])}
        assert f.has_clear_root == want


@settings(max_examples=300, deadline=None)
@given(dags())
def test_siblings_are_never_ancestor_and_descendant(d: Dag) -> None:
    g: nx.DiGraph[str] = nx.DiGraph()
    g.add_nodes_from(n.id for n in d.nodes)
    g.add_edges_from((p.parent, p.child) for p in d.parents)
    for s in gf.build_families(d).siblings:
        assert s.a < s.b
        if s.reason == "common_parent":
            assert not nx.has_path(g, s.a, s.b) and not nx.has_path(g, s.b, s.a)


@settings(max_examples=300, deadline=None)
@given(dags(), st.randoms(use_true_random=False))
def test_order_does_not_matter(d: Dag, rnd: random.Random) -> None:
    def shuffled(t: tuple[object, ...]) -> tuple[object, ...]:
        xs = list(t)
        rnd.shuffle(xs)
        return tuple(xs)

    other = d.model_copy(
        update={k: shuffled(getattr(d, k)) for k in ("nodes", "parents", "undirected")}
    )
    assert gf.build_families(other) == gf.build_families(d)
