"""The API's answers on a hand-built graph: every direction case and placement. No Flask."""

from __future__ import annotations

import pytest

from datasetdna.api import service as sv
from datasetdna.graph.pipeline import pair_key
from datasetdna.graph.schema import (
    DroppedLink,
    Edge,
    Family,
    Graph,
    Node,
    ParentLink,
    SiblingPair,
    UndirectedLink,
)
from datasetdna.index.store import MetaValue


def edge(a: str, b: str, kind: str = "PARENT_OF", d: str = "A_IS_PARENT", p: float = 0.9) -> Edge:
    return Edge(a=a, b=b, p_related=0.8, edge_type=kind, direction=d, p_direction=p)  # type: ignore[arg-type]


@pytest.fixture
def ctx() -> sv.Context:
    ids = ["t:a", "t:b", "t:c", "t:d", "t:e", "t:f"]
    graph = Graph(
        nodes=tuple(Node(id=i) for i in ids),
        parents=(
            ParentLink(parent="t:a", child="t:b", confidence=0.7, direction_source="model"),
            ParentLink(parent="t:c", child="t:d", confidence=0.6, direction_source="upload_dates"),
        ),
        undirected=(UndirectedLink(a="t:a", b="t:e", p_related=0.5, edge_type="PARENT_OF"),),
        dropped=(DroppedLink(parent="t:a", child="t:d", confidence=0.4, reason="transitive"),),
        ancestors=(),
        families=(
            Family(
                id="f1", members=("t:a", "t:b", "t:d", "t:e"), roots=("t:a",), has_clear_root=True
            ),
        ),
        siblings=(SiblingPair(a="t:b", b="t:f", confidence=0.66, reason="model_sibling"),),
    )
    edges = [
        edge("t:a", "t:b"),
        edge("t:c", "t:d", d="UNDETERMINED", p=0.5),
        edge("t:a", "t:e", d="UNDETERMINED", p=0.5),
        edge("t:a", "t:d"),
        edge("t:b", "t:f", kind="SIBLING", d="UNDETERMINED", p=0.5),
        edge("t:a", "t:f", kind="UNRELATED", d="UNDETERMINED", p=0.5),
    ]
    metas: dict[str, dict[str, MetaValue]] = {
        i: {"name": f"table {i[-1]}", "hub": "t"} for i in ids
    }
    return sv.Context({}, metas, {pair_key(e.a, e.b): e for e in edges}, graph, 3)


def test_model_direction(ctx: sv.Context) -> None:
    e = sv.edge_out(ctx, "t:b", "t:a")
    assert (e.parent, e.child, e.direction_source, e.in_graph) == (
        "t:a",
        "t:b",
        "model",
        "parent_link",
    )
    assert "90%" in e.why_direction and "table a (t:a)" in e.why_direction
    assert e.columns is None  # no sketches in this context


def test_upload_dates_direction(ctx: sv.Context) -> None:
    e = sv.edge_out(ctx, "t:c", "t:d")
    assert e.direction_source == "upload_dates" and (e.parent, e.child) == ("t:c", "t:d")
    assert "uploaded first" in e.why_direction


def test_undetermined_sibling_unrelated_and_dropped(ctx: sv.Context) -> None:
    u = sv.edge_out(ctx, "t:a", "t:e")
    assert (u.direction_source, u.parent, u.in_graph) == ("undetermined", None, "related")
    sib = sv.edge_out(ctx, "t:b", "t:f")
    assert sib.in_graph == "sibling" and sib.why_direction.startswith("No direction: siblings")
    un = sv.edge_out(ctx, "t:a", "t:f")
    assert un.in_graph == "not_linked" and "unrelated" in un.why_direction
    dr = sv.edge_out(ctx, "t:a", "t:d")
    assert dr.in_graph == "dropped" and (dr.parent, dr.child) == ("t:a", "t:d")


def test_relatives(ctx: sv.Context) -> None:
    r = sv.relatives(ctx, "t:b")
    assert [x.id for x in r.parents] == ["t:a"] and [x.id for x in r.siblings] == ["t:f"]
    assert r.parents[0].direction_source == "model"
    a = sv.relatives(ctx, "t:a")
    assert [x.id for x in a.children] == ["t:b"] and [x.id for x in a.related] == ["t:e"]
    assert a.checked_not_linked == 1


def test_family_and_stats(ctx: sv.Context) -> None:
    f = sv.family_out(ctx, "f1")
    assert [m.id for m in f.members] == ["t:a", "t:b", "t:d", "t:e"]
    assert [(p.parent, p.child) for p in f.parents] == [("t:a", "t:b")]  # t:c is outside
    st = sv.stats(ctx)
    assert (st.tables, st.pairs_scored, st.related_pairs, st.graph_build) == (6, 6, 5, 3)


def test_not_found(ctx: sv.Context) -> None:
    with pytest.raises(sv.NotFoundError):
        sv.dataset_out(ctx, "t:z")
    with pytest.raises(sv.NotFoundError):
        sv.edge_out(ctx, "t:b", "t:c")
    with pytest.raises(sv.NotFoundError):
        sv.family_out(ctx, "f9")


def test_search_clamps_the_limit(ctx: sv.Context) -> None:
    assert len(sv.search(ctx, "", 10_000).items) == 6
    assert sv.search(ctx, "TABLE A").total == 1
