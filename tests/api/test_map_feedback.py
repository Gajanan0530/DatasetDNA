"""The map endpoint and feedback clicks. No network."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from flask.testing import FlaskClient

from datasetdna.api import schemas as s
from datasetdna.api.app import ApiConfig, create_app
from datasetdna.api.feedback import FeedbackStore, TooSoonError
from datasetdna.api.service import UPLOAD_ID
from tests.integration.crawl_helpers import FakeScorer


def graph(client: FlaskClient, query: str = "") -> s.GraphOut:
    r = client.get(f"/api/graph{query}")
    assert r.status_code == 200, r.get_json()
    return s.GraphOut.model_validate(r.get_json())


def test_graph_whole_and_filtered(client: FlaskClient) -> None:
    g = graph(client)
    assert {n.id for n in g.nodes} == {"fake:a", "fake:b", "fake:c"} and not g.truncated
    ids = {n.id for n in g.nodes}
    assert g.links and all(x.source in ids and x.target in ids for x in g.links)
    pairs = [frozenset((x.source, x.target)) for x in g.links]
    assert len(pairs) == len(set(pairs))  # one link per pair
    assert all(x.kind == "parent" for x in graph(client, "?type=parent").links)
    assert graph(client, "?min_confidence=1").links == []
    assert graph(client, "?hub=nope").nodes == []
    big = graph(client, "?family_min=3")
    assert all(n.family_size >= 3 for n in big.nodes)


@pytest.mark.parametrize(
    "query", ["?type=x", "?min_confidence=2", "?min_confidence=x", "?family_min=0", "?family_min=x"]
)
def test_graph_bad_filters(client: FlaskClient, query: str) -> None:
    r = client.get(f"/api/graph{query}")
    assert r.status_code == 400 and r.get_json()["code"] == "bad_request"


def test_graph_cap(index_dir: Path) -> None:
    from datasetdna.api import service

    ctx = service.load_context(index_dir)
    g = service.graph_out(ctx, max_nodes=2)
    assert len(g.nodes) == 2 and g.total_nodes == 3 and g.truncated


@pytest.fixture
def fb_client(index_dir: Path, tmp_path: Path) -> Iterator[tuple[FlaskClient, Path]]:
    path = tmp_path / "feedback.sqlite"
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=index_dir,
            scorer=FakeScorer(),
            tmp_root=tmp_path / "t",
            feedback_path=path,
        )
    )
    with app.test_client() as c:
        yield c, path


def click(client: FlaskClient, a: str = "fake:a", b: str = "fake:b", **kw: object) -> object:
    body = {"a": a, "b": b, "verdict": "wrong", "shown": {"edge_type": "PARENT_OF", "parent": a}}
    body.update(kw)  # type: ignore[arg-type]
    return client.post("/api/feedback", json=body)


def test_feedback_is_stored_and_counted(fb_client: tuple[FlaskClient, Path]) -> None:
    c, path = fb_client
    r = click(c)
    assert r.status_code == 200 and r.get_json() == {"stored": True}  # type: ignore[attr-defined]
    assert c.get("/api/stats").get_json()["feedback"] == 1
    con = sqlite3.connect(path)
    cols = [r[1] for r in con.execute("PRAGMA table_info(feedback)")]
    rows = con.execute(
        "SELECT a, b, verdict, shown_edge_type, shown_parent FROM feedback"
    ).fetchall()
    con.close()
    assert cols == [
        "id",
        "a",
        "b",
        "verdict",
        "shown_edge_type",
        "shown_parent",
        "at",
    ]  # nothing else
    assert rows == [("fake:a", "fake:b", "wrong", "PARENT_OF", "fake:a")]


def test_a_second_click_too_soon_is_429(fb_client: tuple[FlaskClient, Path]) -> None:
    c, _ = fb_client
    assert click(c).status_code == 200  # type: ignore[attr-defined]
    r = click(c, a="fake:b", b="fake:a", shown={"edge_type": "PARENT_OF", "parent": None})
    assert r.status_code == 429 and r.get_json()["code"] == "too_many"  # type: ignore[attr-defined]


def test_feedback_on_an_upload_pair(fb_client: tuple[FlaskClient, Path]) -> None:
    c, _ = fb_client
    r = click(
        c,
        a="fake:c",
        b=UPLOAD_ID,
        verdict="right",
        shown={"edge_type": "PARENT_OF", "parent": "fake:c"},
    )
    assert r.status_code == 200  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"a": "fake:nope"}, 404),
        ({"verdict": "maybe"}, 400),
        ({"shown": {"edge_type": "PARENT_OF", "parent": "fake:c"}}, 400),
        ({"comment": "free text is refused"}, 400),
        ({"a": "x" * 300}, 400),
    ],
)
def test_bad_feedback(
    fb_client: tuple[FlaskClient, Path], change: dict[str, object], status: int
) -> None:
    c, path = fb_client
    r = click(c, **change)  # type: ignore[arg-type]
    assert r.status_code == status  # type: ignore[attr-defined]
    assert FeedbackStore(path).count() == 0


def test_rate_limit_clock() -> None:
    t = [0.0]
    store = FeedbackStore(Path("/nonexistent/never-written.sqlite"), clock=lambda: t[0])
    store._last[("a", "b")] = 0.0
    t[0] = 5.0
    with pytest.raises(TooSoonError):
        store.record("b", "a", "right", "SIBLING", None)


def test_one_link_per_pair_most_specific_wins(index_dir: Path) -> None:
    from datasetdna.api import service
    from datasetdna.graph.schema import SiblingPair, UndirectedLink

    ctx = service.load_context(index_dir)
    assert ctx.graph is not None
    a, b = sorted(ctx.metas)[:2]
    g = ctx.graph.model_copy(
        update={
            "parents": [],
            "undirected": [UndirectedLink(a=a, b=b, p_related=0.9, edge_type="SIBLING")],
            "siblings": [SiblingPair(a=a, b=b, confidence=0.8, reason="model_sibling")],
        }
    )
    ctx2 = service.Context(ctx.sketches, ctx.metas, ctx.edges, g, ctx.build)
    links = service.graph_out(ctx2).links
    assert [(x.kind, x.confidence) for x in links] == [("sibling", 0.8)]
