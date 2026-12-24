"""Turn the model's pair verdicts into a lineage DAG.

Contract: docs/contracts/builder.md (v1.0). Brief: docs/briefs/builder.md.
Types: datasetdna/graph/schema.py (schema v1, D-063).

Design choices (owner, 2026-12-24, D-064): the weakest arrow on any cycle goes first,
across the whole graph, until no cycle is left; ``networkx`` is used for strongly
connected components, transitive reduction, and (via a hand-written best-path search,
since the product of confidences along a path is what matters, not its length) the
ancestor links.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx

from datasetdna.graph.schema import (
    AncestorLink,
    Dag,
    DirectionSource,
    DroppedLink,
    Edge,
    Label,
    Node,
    ParentLink,
    UndirectedLink,
)

MIN_RELATED = 0.5
ABS_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class _Arrow:
    """One kept, directed edge, before cycle-breaking and reduction."""

    confidence: float
    direction_source: DirectionSource
    labels: tuple[Label, ...]
    evidence: tuple[str, ...]


def build_dag(
    nodes: Sequence[Node],
    edges: Sequence[Edge],
    *,
    min_related: float = MIN_RELATED,
) -> Dag:
    """Turn the model's pair verdicts (``edges``) into a lineage ``Dag``.

    Pure: doesn't read files, use randomness, or change ``nodes``/``edges``.
    """
    if not (0.0 <= min_related <= 1.0):
        raise ValueError(f"min_related must be within [0, 1], got {min_related!r}")

    ids = [n.id for n in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("two nodes share an id")
    id_set = set(ids)
    by_id = {n.id: n for n in nodes}

    seen_pairs: set[frozenset[str]] = set()
    for e in edges:
        missing = [x for x in (e.a, e.b) if x not in id_set]
        if missing:
            names = ", ".join(repr(x) for x in missing)
            raise ValueError(f"edge names a table not in nodes: {names}")
        pair = frozenset((e.a, e.b))
        if pair in seen_pairs:
            raise ValueError(f"two edges join the same pair: {e.a!r}, {e.b!r}")
        seen_pairs.add(pair)

    kept = [e for e in edges if e.p_related >= min_related]

    arrows, undirected = _classify(kept, by_id)
    dropped: list[DroppedLink] = []

    graph: nx.DiGraph[str] = nx.DiGraph()
    graph.add_nodes_from(id_set)
    graph.add_edges_from(arrows)

    _break_cycles(graph, arrows, dropped)
    _reduce_transitively(graph, arrows, dropped)
    ancestors = _ancestor_links(graph, arrows)

    parents = tuple(
        ParentLink(
            parent=u,
            child=v,
            confidence=arrows[(u, v)].confidence,
            direction_source=arrows[(u, v)].direction_source,
            labels=arrows[(u, v)].labels,
            evidence=arrows[(u, v)].evidence,
        )
        for u, v in sorted(graph.edges)
    )
    return Dag(
        nodes=tuple(sorted(nodes, key=lambda n: n.id)),
        parents=parents,
        undirected=tuple(sorted(undirected, key=lambda u: (u.a, u.b))),
        dropped=tuple(sorted(dropped, key=lambda d: (d.parent, d.child))),
        ancestors=tuple(sorted(ancestors, key=lambda x: (x.ancestor, x.descendant))),
    )


def _classify(
    kept: Sequence[Edge], by_id: dict[str, Node]
) -> tuple[dict[tuple[str, str], _Arrow], list[UndirectedLink]]:
    """Section 3.3: each kept edge becomes one arrow or one undirected link."""
    arrows: dict[tuple[str, str], _Arrow] = {}
    undirected: list[UndirectedLink] = []

    for e in kept:
        if e.edge_type != "PARENT_OF":
            a, b = sorted((e.a, e.b))
            undirected.append(
                UndirectedLink(a=a, b=b, p_related=e.p_related, edge_type=e.edge_type)
            )
            continue

        source: DirectionSource
        if e.direction == "A_IS_PARENT":
            parent, child, q_parent, source = e.a, e.b, e.p_direction, "model"
        elif e.direction == "B_IS_PARENT":
            parent, child, q_parent, source = e.b, e.a, 1.0 - e.p_direction, "model"
        else:
            da, db = by_id[e.a].upload_date, by_id[e.b].upload_date
            if da is not None and db is not None and da != db:
                if da < db:
                    parent, child, q_parent = e.a, e.b, e.p_direction
                else:
                    parent, child, q_parent = e.b, e.a, 1.0 - e.p_direction
                source = "upload_dates"
            else:
                a, b = sorted((e.a, e.b))
                undirected.append(
                    UndirectedLink(a=a, b=b, p_related=e.p_related, edge_type="PARENT_OF")
                )
                continue

        arrows[(parent, child)] = _Arrow(
            confidence=e.p_related * q_parent,
            direction_source=source,
            labels=e.labels,
            evidence=e.evidence,
        )

    return arrows, undirected


def _break_cycles(
    graph: nx.DiGraph[str],
    arrows: dict[tuple[str, str], _Arrow],
    dropped: list[DroppedLink],
) -> None:
    """Section 3.4: drop the weakest arrow on any cycle, across the whole graph, until acyclic."""
    while True:
        multi = [c for c in nx.strongly_connected_components(graph) if len(c) > 1]
        if not multi:
            return
        candidates = [(u, v) for comp in multi for u, v in graph.edges if u in comp and v in comp]
        lowest = min(arrows[e].confidence for e in candidates)
        tied = [e for e in candidates if arrows[e].confidence - lowest <= ABS_TOL]
        victim = min(tied)
        dropped.append(
            DroppedLink(
                parent=victim[0],
                child=victim[1],
                confidence=arrows[victim].confidence,
                reason="cycle",
            )
        )
        graph.remove_edge(*victim)
        del arrows[victim]


def _reduce_transitively(
    graph: nx.DiGraph[str],
    arrows: dict[tuple[str, str], _Arrow],
    dropped: list[DroppedLink],
) -> None:
    """Section 3.5: drop each arrow for which a longer path already exists."""
    reduced = nx.transitive_reduction(graph)
    to_drop = [e for e in graph.edges if not reduced.has_edge(*e)]
    for u, v in to_drop:
        dropped.append(
            DroppedLink(
                parent=u,
                child=v,
                confidence=arrows[(u, v)].confidence,
                reason="transitive",
            )
        )
        del arrows[(u, v)]
    graph.remove_edges_from(to_drop)


def _ancestor_links(
    graph: nx.DiGraph[str], arrows: dict[tuple[str, str], _Arrow]
) -> list[AncestorLink]:
    """Section 3.6: for every pair joined by a path of two or more arrows, the best path.

    Only visits tables reachable from ``u`` (``nx.descendants`` is a BFS that stops at
    the reachable set), instead of every later table in topological order: on a real,
    mostly-unlinked hub this is far smaller than the whole node set.
    """
    conf = {pair: info.confidence for pair, info in arrows.items()}
    topo = list(nx.topological_sort(graph))
    pos = {node: i for i, node in enumerate(topo)}

    out: list[AncestorLink] = []
    for u in topo:
        reachable = nx.descendants(graph, u)
        if not reachable:
            continue
        order = sorted(reachable, key=pos.__getitem__)

        best: dict[str, tuple[float, tuple[str, ...]]] = {u: (1.0, (u,))}
        for v in order:
            candidates = [
                (best[p][0] * conf[(p, v)], best[p][1] + (v,))
                for p in graph.predecessors(v)
                if p in best
            ]
            top = max(prod for prod, _ in candidates)
            tied = [c for c in candidates if top - c[0] <= ABS_TOL]
            best[v] = min(tied, key=lambda c: c[1])

        for w in order:
            if graph.has_edge(u, w):
                continue
            prod, path = best[w]
            out.append(AncestorLink(ancestor=u, descendant=w, confidence=prod, path=path))
    return out
