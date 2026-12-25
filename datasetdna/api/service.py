"""What the API answers, as plain functions over an in-memory view of the index.

The view holds the sketch store's metadata and sketches, the stored verdicts and the
latest built graph. Flask (`app.py`) only parses requests and turns these answers into
JSON, so every rule here is tested without a server.

A lookup scores an uploaded sketch against its candidates with the frozen model and
rebuilds a small graph (upload, candidates and the verdicts among them) with the owner's
`build_dag` and `build_families`. Nothing about the upload is kept (D-072).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from datasetdna.align.column_matcher import match_columns
from datasetdna.api import schemas as s
from datasetdna.fingerprint.table_sketch import TableSketch
from datasetdna.graph import pipeline
from datasetdna.graph.builder import build_dag
from datasetdna.graph.families import build_families
from datasetdna.graph.schema import Edge, Graph, Node
from datasetdna.graph.storage import GraphStore
from datasetdna.index.lsh import CandidateIndex
from datasetdna.index.store import MetaValue, SketchStore

Pair = tuple[str, str]
Scorer = Callable[[Mapping[str, TableSketch], Sequence[Pair]], list[Edge]]

UPLOAD_ID = "upload:your-table"
UPLOAD_NAME = "your table"
DEFAULT_SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 200


class NotFoundError(LookupError):
    """An id the index does not hold."""


@dataclass
class Context:
    """What the answers are computed from: tables, verdicts and a built graph."""

    sketches: dict[str, TableSketch]
    metas: dict[str, dict[str, MetaValue]]
    edges: dict[Pair, Edge]
    graph: Graph | None
    build: int | None = None
    _index: CandidateIndex | None = field(default=None, repr=False)

    def name(self, table_id: str) -> str:
        if table_id == UPLOAD_ID:
            return UPLOAD_NAME
        return str(self.metas.get(table_id, {}).get("name", ""))

    def candidate_index(self) -> CandidateIndex:
        if self._index is None:
            index = CandidateIndex()
            for tid in sorted(self.sketches):
                index.add(tid, self.sketches[tid])
            self._index = index
        return self._index


def _latest_build(path: Path) -> int | None:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT MAX(build) FROM graphs").fetchone()
    finally:
        con.close()
    return None if row is None or row[0] is None else int(row[0])


def load_context(folder: Path) -> Context:
    """Read the index folder (``sketches.sqlite``, ``graph.sqlite``); missing files mean empty."""
    sketches: dict[str, TableSketch] = {}
    metas: dict[str, dict[str, MetaValue]] = {}
    if (folder / "sketches.sqlite").exists():
        with SketchStore(folder / "sketches.sqlite") as store:
            for tid, sk in store.items():
                sketches[tid] = sk
                metas[tid] = store.meta(tid)
    edges: dict[Pair, Edge] = {}
    graph: Graph | None = None
    build: int | None = None
    if (folder / "graph.sqlite").exists():
        with GraphStore(folder / "graph.sqlite") as graphs:
            edges = {pipeline.pair_key(e.a, e.b): e for e in graphs.edges()}
            graph = graphs.latest_graph()
        build = _latest_build(folder / "graph.sqlite")
    return Context(sketches, metas, edges, graph, build)


# --------------------------------------------------------------------------- datasets


def family_of(graph: Graph | None) -> dict[str, str]:
    if graph is None:
        return {}
    return {m: f.id for f in graph.families for m in f.members}


def _int(v: MetaValue | None) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def dataset_out(
    ctx: Context, table_id: str, families: Mapping[str, str] | None = None
) -> s.DatasetOut:
    if table_id not in ctx.metas:
        raise NotFoundError(table_id)
    m = ctx.metas[table_id]
    node = pipeline.node_from_meta(table_id, m)
    fams = family_of(ctx.graph) if families is None else families
    return s.DatasetOut(
        id=table_id,
        hub=str(m.get("hub", table_id.split(":", 1)[0])),
        name=str(m.get("name", "")),
        n_rows=_int(m.get("n_rows")),
        n_cols=_int(m.get("n_cols")),
        upload_date=node.upload_date,
        date_year_only=bool(m.get("date_year_only", False)),
        licence=str(m.get("licence", "")),
        publishable=bool(m.get("publishable", False)),
        source_url=str(m.get("source_url", "")),
        family_id=fams.get(table_id),
    )


def search(ctx: Context, q: str = "", limit: int = DEFAULT_SEARCH_LIMIT) -> s.DatasetListOut:
    """Tables whose id or name contains ``q`` (case ignored), sorted by id."""
    needle = q.strip().lower()
    hits = [
        tid
        for tid in sorted(ctx.metas)
        if not needle or needle in tid.lower() or needle in ctx.name(tid).lower()
    ]
    fams = family_of(ctx.graph)
    limit = max(1, min(limit, MAX_SEARCH_LIMIT))
    return s.DatasetListOut(
        items=[dataset_out(ctx, t, fams) for t in hits[:limit]], total=len(hits)
    )


def stats(ctx: Context, feedback: int = 0) -> s.StatsOut:
    hubs: dict[str, int] = {}
    for tid in ctx.metas:
        hub = str(ctx.metas[tid].get("hub", tid.split(":", 1)[0]))
        hubs[hub] = hubs.get(hub, 0) + 1
    g = ctx.graph
    return s.StatsOut(
        tables=len(ctx.metas),
        hubs=dict(sorted(hubs.items())),
        pairs_scored=len(ctx.edges),
        related_pairs=sum(e.edge_type != "UNRELATED" for e in ctx.edges.values()),
        parent_links=0 if g is None else len(g.parents),
        families_with_2_or_more=0 if g is None else sum(len(f.members) >= 2 for f in g.families),
        graph_build=ctx.build,
        feedback=feedback,
    )


# --------------------------------------------------------------------------- relatives


def relatives(ctx: Context, table_id: str) -> s.RelativesOut:
    if table_id not in ctx.metas and table_id != UPLOAD_ID:
        raise NotFoundError(table_id)
    g = ctx.graph
    parents: list[s.LinkOut] = []
    children: list[s.LinkOut] = []
    siblings: list[s.LinkOut] = []
    related: list[s.LinkOut] = []
    if g is not None:
        for p in g.parents:
            if table_id in (p.parent, p.child):
                other = p.parent if p.child == table_id else p.child
                (parents if p.child == table_id else children).append(
                    s.LinkOut(
                        id=other,
                        name=ctx.name(other),
                        relation="parent" if p.child == table_id else "child",
                        confidence=p.confidence,
                        direction_source=p.direction_source,
                        labels=list(p.labels),
                    )
                )
        for sp in g.siblings:
            if table_id in (sp.a, sp.b):
                other = sp.b if sp.a == table_id else sp.a
                siblings.append(
                    s.LinkOut(
                        id=other,
                        name=ctx.name(other),
                        relation="sibling",
                        confidence=sp.confidence,
                        sibling_reason=sp.reason,
                    )
                )
        sib_ids = {x.id for x in siblings}
        for u in g.undirected:
            if table_id in (u.a, u.b):
                other = u.b if u.a == table_id else u.a
                if other not in sib_ids:
                    related.append(
                        s.LinkOut(
                            id=other,
                            name=ctx.name(other),
                            relation="related",
                            confidence=u.p_related,
                        )
                    )
    not_linked = sum(
        e.edge_type == "UNRELATED" and table_id in (e.a, e.b) for e in ctx.edges.values()
    )

    def by_conf(xs: list[s.LinkOut]) -> list[s.LinkOut]:
        return sorted(xs, key=lambda x: (-x.confidence, x.id))

    return s.RelativesOut(
        id=table_id,
        parents=by_conf(parents),
        children=by_conf(children),
        siblings=by_conf(siblings),
        related=by_conf(related),
        checked_not_linked=not_linked,
    )


# --------------------------------------------------------------------------- one edge

InGraph = Literal["parent_link", "dropped", "related", "sibling", "not_linked"]


def _placement(
    g: Graph | None, a: str, b: str
) -> tuple[InGraph, str | None, str | None, float | None, str | None]:
    """Where the pair sits in the built graph: (place, parent, child, confidence, source)."""
    if g is None:
        return "not_linked", None, None, None, None
    for p in g.parents:
        if {p.parent, p.child} == {a, b}:
            return "parent_link", p.parent, p.child, p.confidence, p.direction_source
    for d in g.dropped:
        if {d.parent, d.child} == {a, b}:
            return "dropped", d.parent, d.child, d.confidence, None
    for sp in g.siblings:
        if {sp.a, sp.b} == {a, b}:
            return "sibling", None, None, sp.confidence, None
    for u in g.undirected:
        if {u.a, u.b} == {a, b}:
            return "related", None, None, u.p_related, None
    return "not_linked", None, None, None, None


def _model_parent(e: Edge) -> tuple[str | None, str | None]:
    if e.edge_type != "PARENT_OF" or e.direction == "UNDETERMINED":
        return None, None
    return (e.a, e.b) if e.direction == "A_IS_PARENT" else (e.b, e.a)


def column_mapping(
    ctx: Context, child: str, parent: str, orientation: Literal["decided", "assumed"]
) -> s.ColumnMappingOut | None:
    if child not in ctx.sketches or parent not in ctx.sketches:
        return None
    al = match_columns(ctx.sketches[child], ctx.sketches[parent])
    return s.ColumnMappingOut(
        child=child,
        parent=parent,
        orientation=orientation,
        pairs=[
            s.ColumnMatchOut(
                child=p.child,
                parent=p.parent,
                score=min(1.0, max(0.0, float(p.score))),
                transform=str(getattr(p.transform.kind, "value", p.transform.kind)),
                step=p.transform.step,
                factor=p.transform.factor,
                offset=p.transform.offset,
                n_bins=p.transform.n_bins,
            )
            for p in al.pairs
        ],
        new_in_child=list(al.new),
        dropped_from_parent=list(al.dropped),
    )


def _label(ctx: Context, table_id: str) -> str:
    name = ctx.name(table_id)
    return f"{name} ({table_id})" if name and name != table_id else table_id


def edge_out(ctx: Context, a: str, b: str) -> s.EdgeOut:
    key = pipeline.pair_key(a, b)
    if key not in ctx.edges:
        raise NotFoundError(f"{a} {b}")
    e = ctx.edges[key]
    place, parent, child, confidence, source = _placement(ctx.graph, e.a, e.b)
    if parent is None:
        parent, child = _model_parent(e)
    p_a = e.p_direction
    if e.edge_type != "PARENT_OF":
        dsource: Literal["model", "upload_dates", "undetermined"] = "undetermined"
        why = (
            "No direction: siblings share a source, neither came from the other."
            if e.edge_type == "SIBLING"
            else "No direction: the tables were judged unrelated."
        )
    elif source == "upload_dates":
        dsource = "upload_dates"
        why = (
            f"The model could not decide; {_label(ctx, parent or '')} was uploaded first, "
            "so it is taken as "
            "the parent. Upload dates only break ties."
        )
    elif parent is not None:
        dsource = "model"
        p_parent = p_a if parent == e.a else 1.0 - p_a
        why = (
            f"The model gives {p_parent:.0%} that {_label(ctx, parent)} is the parent of "
            f"{_label(ctx, child or '')}."
        )
    else:
        dsource = "undetermined"
        why = "The model could not decide, and no upload dates break the tie."
    columns = None
    if e.edge_type != "UNRELATED":
        if parent is not None and child is not None:
            columns = column_mapping(ctx, child, parent, "decided")
        else:
            columns = column_mapping(ctx, e.b, e.a, "assumed")
    return s.EdgeOut(
        a=e.a,
        b=e.b,
        a_name=ctx.name(e.a),
        b_name=ctx.name(e.b),
        edge_type=e.edge_type,
        p_related=e.p_related,
        p_a_is_parent=p_a,
        parent=parent,
        child=child,
        direction_source=dsource,
        why_direction=why,
        in_graph=place,
        confidence=confidence,
        labels=list(e.labels),
        evidence=list(e.evidence),
        columns=columns,
    )


# --------------------------------------------------------------------------- families


def family_out(ctx: Context, family_id: str) -> s.FamilyOut:
    g = ctx.graph
    fam = None if g is None else next((f for f in g.families if f.id == family_id), None)
    if g is None or fam is None:
        raise NotFoundError(family_id)
    members = set(fam.members)
    fams = family_of(g)
    return s.FamilyOut(
        id=fam.id,
        members=[dataset_out(ctx, m, fams) for m in sorted(members) if m in ctx.metas],
        roots=list(fam.roots),
        has_clear_root=fam.has_clear_root,
        parents=[
            s.ParentLinkOut(
                parent=p.parent,
                child=p.child,
                confidence=p.confidence,
                direction_source=p.direction_source,
            )
            for p in g.parents
            if p.parent in members and p.child in members
        ],
        related=[
            s.RelatedLinkOut(a=u.a, b=u.b, p_related=u.p_related)
            for u in g.undirected
            if u.a in members and u.b in members
        ],
        siblings=[
            s.SiblingOut(a=x.a, b=x.b, confidence=x.confidence, reason=x.reason)
            for x in g.siblings
            if x.a in members and x.b in members
        ],
    )


# --------------------------------------------------------------------------- lookup


def lookup(
    ctx: Context,
    sketch: TableSketch,
    scorer: Scorer,
    *,
    source: Literal["sketch", "file"],
    k: int = pipeline.K,
) -> s.LookupOut:
    """Where ``sketch`` would sit among the indexed tables. Reads the index, writes nothing."""
    cands = (
        [x.table_id for x in ctx.candidate_index().query(sketch, limit=k)] if ctx.sketches else []
    )
    sketches = {c: ctx.sketches[c] for c in cands}
    sketches[UPLOAD_ID] = sketch
    new = scorer(sketches, [pipeline.pair_key(UPLOAD_ID, c) for c in cands]) if cands else []
    inner = [e for (x, y), e in ctx.edges.items() if x in sketches and y in sketches]
    nodes = [pipeline.node_from_meta(c, ctx.metas[c]) for c in cands]
    nodes.append(
        Node(id=UPLOAD_ID, name=UPLOAD_NAME, n_rows=sketch.n_rows, n_cols=len(sketch.columns))
    )
    dag = build_dag(nodes, [*new, *inner])
    graph = Graph.combine(dag, build_families(dag))
    mini = Context(
        sketches=sketches,
        metas={c: ctx.metas[c] for c in cands},
        edges={pipeline.pair_key(e.a, e.b): e for e in [*inner, *new]},
        graph=graph,
    )
    linked = [e for e in new if e.edge_type != "UNRELATED"]
    return s.LookupOut(
        id=UPLOAD_ID,
        source=source,
        n_rows=sketch.n_rows,
        n_cols=len(sketch.columns) + len(sketch.dropped),
        candidates_checked=len(cands),
        relatives=relatives(mini, UPLOAD_ID),
        edges=[edge_out(mini, e.a, e.b) for e in sorted(linked, key=lambda e: -e.p_related)],
    )


# --------------------------------------------------------------------------- the map

MAX_MAP_NODES = 2000
LINK_KINDS = ("parent", "related", "sibling")


def graph_out(
    ctx: Context,
    *,
    hub: str = "",
    kind: str = "all",
    min_confidence: float = 0.0,
    family_min: int = 1,
    max_nodes: int = MAX_MAP_NODES,
) -> s.GraphOut:
    """The whole graph after the filters. Nodes are kept by hub and family size; links
    by kind and confidence, between kept nodes only."""
    g = ctx.graph
    fam_of = family_of(g)
    size = {} if g is None else {f.id: len(f.members) for f in g.families}
    kept = [
        tid
        for tid in sorted(ctx.metas)
        if (not hub or str(ctx.metas[tid].get("hub", "")) == hub)
        and size.get(fam_of.get(tid, ""), 1) >= family_min
    ]
    total = len(kept)
    kept = kept[:max_nodes]
    keep = set(kept)
    links: list[s.MapLinkOut] = []
    if g is not None:
        raw: list[s.MapLinkOut] = [
            *(
                s.MapLinkOut(
                    source=p.parent,
                    target=p.child,
                    kind="parent",
                    confidence=p.confidence,
                    direction_source=p.direction_source,
                )
                for p in g.parents
            ),
            *(
                s.MapLinkOut(source=u.a, target=u.b, kind="related", confidence=u.p_related)
                for u in g.undirected
            ),
            *(
                s.MapLinkOut(source=x.a, target=x.b, kind="sibling", confidence=x.confidence)
                for x in g.siblings
            ),
        ]
        # One link per pair, the most specific: parent, then sibling, then related.
        rank = {"parent": 0, "sibling": 1, "related": 2}
        best: dict[tuple[str, str], s.MapLinkOut] = {}
        for x in raw:
            k = (min(x.source, x.target), max(x.source, x.target))
            if k not in best or rank[x.kind] < rank[best[k].kind]:
                best[k] = x
        links = [
            x
            for x in best.values()
            if x.source in keep
            and x.target in keep
            and (kind == "all" or x.kind == kind)
            and x.confidence >= min_confidence
        ]
    nodes = [
        s.MapNodeOut(
            id=t,
            name=ctx.name(t),
            hub=str(ctx.metas[t].get("hub", t.split(":", 1)[0])),
            family_id=fam_of.get(t),
            family_size=size.get(fam_of.get(t, ""), 1),
        )
        for t in kept
    ]
    return s.GraphOut(nodes=nodes, links=links, total_nodes=total, truncated=total > len(kept))


# --------------------------------------------------------------------------- feedback


def check_feedback(ctx: Context, fb: s.FeedbackIn) -> None:
    """A click must name a pair this index scored, or the upload and an indexed table."""
    if UPLOAD_ID in (fb.a, fb.b):
        other = fb.b if fb.a == UPLOAD_ID else fb.a
        if other not in ctx.metas:
            raise NotFoundError(other)
    elif pipeline.pair_key(fb.a, fb.b) not in ctx.edges:
        raise NotFoundError(f"{fb.a} {fb.b}")
    if fb.shown.parent not in (None, fb.a, fb.b):
        raise ValueError("shown.parent must be one of the pair, or empty")
