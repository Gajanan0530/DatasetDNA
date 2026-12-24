"""Group a lineage DAG into families, roots and sibling pairs.

Contract: docs/contracts/families.md (v1.0). Brief: docs/briefs/families.md.
Types: datasetdna/graph/schema.py (schema v1, D-063).

Design choices (owner, 2026-12-24, D-065): a lone table is a family of one (choice A);
a family's id is ``"fam:"`` plus its smallest member id (choice B).
"""

from __future__ import annotations

import networkx as nx

from datasetdna.graph.schema import Dag, Families, Family, SiblingPair


def build_families(dag: Dag) -> Families:
    """Find the families, their roots and the sibling pairs in ``dag``.

    Pure. ``dag`` is trusted to come from ``build_dag``: acyclic arrows, and every
    link's ids present in ``dag.nodes``. A link naming a table not in ``dag.nodes``
    raises ``ValueError``.
    """
    id_set = {n.id for n in dag.nodes}
    for p in dag.parents:
        _check_known(p.parent, p.child, id_set)
    for u in dag.undirected:
        _check_known(u.a, u.b, id_set)

    link_graph: nx.Graph[str] = nx.Graph()
    link_graph.add_nodes_from(id_set)
    link_graph.add_edges_from((p.parent, p.child) for p in dag.parents)
    link_graph.add_edges_from((u.a, u.b) for u in dag.undirected)

    parent_graph: nx.DiGraph[str] = nx.DiGraph()
    parent_graph.add_nodes_from(id_set)
    parent_graph.add_edges_from((p.parent, p.child) for p in dag.parents)
    children = {p.child for p in dag.parents}

    families = []
    for members in nx.connected_components(link_graph):
        sorted_members = tuple(sorted(members))
        roots = tuple(sorted(m for m in sorted_members if m not in children))
        has_clear_root = len(roots) == 1
        families.append(
            Family(
                id=f"fam:{sorted_members[0]}",
                members=sorted_members,
                roots=roots,
                has_clear_root=has_clear_root,
            )
        )
    families.sort(key=lambda f: f.id)

    siblings = _siblings(dag, parent_graph)

    return Families(families=tuple(families), siblings=tuple(siblings))


def _check_known(a: str, b: str, id_set: set[str]) -> None:
    missing = [x for x in (a, b) if x not in id_set]
    if missing:
        names = ", ".join(repr(x) for x in missing)
        raise ValueError(f"link names a table not in dag.nodes: {names}")


def _siblings(dag: Dag, parent_graph: nx.DiGraph[str]) -> list[SiblingPair]:
    """Section 2.2: a common-parent pair wins; otherwise a model SIBLING link."""
    conf_by_parent_child = {(p.parent, p.child): p.confidence for p in dag.parents}

    by_parent: dict[str, list[str]] = {}
    for p in dag.parents:
        by_parent.setdefault(p.parent, []).append(p.child)

    best: dict[tuple[str, str], float] = {}
    for parent, kids in by_parent.items():
        kids_sorted = sorted(kids)
        for i, x in enumerate(kids_sorted):
            for y in kids_sorted[i + 1 :]:
                score = conf_by_parent_child[(parent, x)] * conf_by_parent_child[(parent, y)]
                key = (x, y)
                if key not in best or score > best[key]:
                    best[key] = score

    out = [
        SiblingPair(a=a, b=b, confidence=conf, reason="common_parent")
        for (a, b), conf in best.items()
    ]

    for u in dag.undirected:
        if u.edge_type != "SIBLING":
            continue
        key = (u.a, u.b)
        if key in best:
            continue
        out.append(SiblingPair(a=u.a, b=u.b, confidence=u.p_related, reason="model_sibling"))

    out.sort(key=lambda s: (s.a, s.b))
    return out
