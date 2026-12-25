"""Every endpoint against its schema: status codes, response models, errors. No network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from flask.testing import FlaskClient
from pydantic import BaseModel

from datasetdna.api import openapi
from datasetdna.api import schemas as s
from datasetdna.api.app import ApiConfig, create_app


def ok(client: FlaskClient, url: str, model: type[BaseModel]) -> Any:
    r = client.get(url)
    assert r.status_code == 200, r.get_json()
    assert r.mimetype == "application/json"
    return model.model_validate(r.get_json())


def err(client: FlaskClient, url: str, status: int, code: str, method: str = "get") -> None:
    r = getattr(client, method)(url)
    assert r.status_code == status
    body = s.ErrorOut.model_validate(r.get_json())
    assert body.code == code


def test_health(client: FlaskClient) -> None:
    h = ok(client, "/api/health", s.HealthOut)
    assert h.index_tables == 3 and h.model_loaded and h.graph_build == 1


def test_stats(client: FlaskClient) -> None:
    st = ok(client, "/api/stats", s.StatsOut)
    assert st.tables == 3 and st.hubs == {"fake": 3} and st.pairs_scored >= st.related_pairs > 0


def test_search(client: FlaskClient) -> None:
    every = ok(client, "/api/datasets", s.DatasetListOut)
    assert every.total == 3 and [d.id for d in every.items] == ["fake:a", "fake:b", "fake:c"]
    one = ok(client, "/api/datasets?q=TABLE%20B", s.DatasetListOut)
    assert [d.id for d in one.items] == ["fake:b"]
    assert ok(client, "/api/datasets?limit=1", s.DatasetListOut).total == 3
    err(client, "/api/datasets?limit=0", 400, "bad_request")
    err(client, "/api/datasets?limit=x", 400, "bad_request")


def test_dataset(client: FlaskClient) -> None:
    d = ok(client, "/api/datasets/fake:b", s.DatasetOut)
    assert d.name == "table b" and d.n_rows == 200 and d.licence == "CC0" and d.family_id
    err(client, "/api/datasets/fake:nope", 404, "not_found")


def test_relatives(client: FlaskClient) -> None:
    rel = ok(client, "/api/datasets/fake:a/relatives", s.RelativesOut)
    linked = rel.parents + rel.children + rel.siblings + rel.related
    assert any(x.id == "fake:b" for x in linked)
    assert all(0 <= x.confidence <= 1 for x in linked)
    err(client, "/api/datasets/fake:nope/relatives", 404, "not_found")


def test_edge_with_column_mapping(client: FlaskClient) -> None:
    e = ok(client, "/api/edges/fake:a/fake:b", s.EdgeOut)
    assert (e.a, e.b) == ("fake:a", "fake:b") and e.edge_type == "PARENT_OF"
    assert e.why_direction and e.evidence
    assert e.columns is not None and e.columns.pairs
    assert {p.child for p in e.columns.pairs} <= {
        "age",
        "income",
        "city",
        "score",
        "label",
        "secret",
    }
    flipped = ok(client, "/api/edges/fake:b/fake:a", s.EdgeOut)
    assert flipped == e  # the pair is the same whichever way it is asked
    err(client, "/api/edges/fake:a/fake:nope", 404, "not_found")


def test_family(client: FlaskClient) -> None:
    fam_id = ok(client, "/api/datasets/fake:a", s.DatasetOut).family_id
    f = ok(client, f"/api/families/{fam_id}", s.FamilyOut)
    ids = {m.id for m in f.members}
    assert "fake:a" in ids and set(f.roots) <= ids
    assert all(p.parent in ids and p.child in ids for p in f.parents)
    err(client, "/api/families/nope", 404, "not_found")


def test_unknown_route_and_method(client: FlaskClient) -> None:
    err(client, "/api/nope", 404, "not_found")
    err(client, "/api/stats", 405, "method_not_allowed", method="post")


def test_lookup_without_a_model_is_503(index_dir: Path, tmp_path: Path) -> None:
    app = create_app(ApiConfig(work_dir=index_dir, scorer=None, tmp_root=tmp_path))
    with app.test_client() as c:
        assert s.HealthOut.model_validate(c.get("/api/health").get_json()).model_loaded is False
        r = c.post("/api/lookup", json={"sketch": {}})
        assert r.status_code == 503 and r.get_json()["code"] == "no_model"


def test_empty_index_still_answers(tmp_path: Path) -> None:
    app = create_app(ApiConfig(work_dir=tmp_path / "none", tmp_root=tmp_path / "t"))
    with app.test_client() as c:
        assert c.get("/api/stats").get_json()["tables"] == 0
        assert c.get("/api/datasets").get_json() == {"items": [], "total": 0}


def test_the_index_is_reread_when_it_changes(tmp_path: Path) -> None:
    from tests.api.conftest import build_index

    folder = tmp_path / "idx"
    app = create_app(ApiConfig(work_dir=folder, tmp_root=tmp_path / "t"))
    with app.test_client() as c:
        assert c.get("/api/stats").get_json()["tables"] == 0
        build_index(folder)
        assert c.get("/api/stats").get_json()["tables"] == 3


# --------------------------------------------------------------------------- OpenAPI


def test_openapi_lists_every_route(client: FlaskClient) -> None:
    doc = client.get("/api/openapi.json").get_json()
    assert doc["openapi"].startswith("3.1")
    rules = {
        (m.lower(), r.rule)
        for r in client.application.url_map.iter_rules()
        if r.rule.startswith("/api/") and r.endpoint not in ("openapi", "docs", "static")
        for m in (r.methods or set()) - {"HEAD", "OPTIONS"}
    }
    documented = {(r.method, r.flask_rule) for r in openapi.ROUTES}
    assert rules == documented
    for r in openapi.ROUTES:
        op = doc["paths"][r.path][r.method]
        ref = op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
        assert ref.rsplit("/", 1)[1] in doc["components"]["schemas"]
        for code in r.errors:
            assert str(code) in op["responses"]


@pytest.mark.parametrize("route", openapi.ROUTES, ids=lambda r: r.endpoint)
def test_every_schema_is_in_components(route: openapi.Route) -> None:
    doc = openapi.document()
    assert route.response.__name__ in doc["components"]["schemas"]
    assert "ErrorOut" in doc["components"]["schemas"]


def test_docs_page_has_no_scripts(client: FlaskClient) -> None:
    r = client.get("/api/docs")
    page = r.get_data(as_text=True)
    assert r.status_code == 200 and "/api/lookup" in page and "<script" not in page.lower()


def test_the_built_ui_is_served_with_a_router_fallback(index_dir: Path, tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    app = create_app(ApiConfig(work_dir=index_dir, tmp_root=tmp_path / "t", web_dist=dist))
    with app.test_client() as c:
        assert "id=root" in c.get("/").get_data(as_text=True)
        assert "id=root" in c.get("/dataset/fake:a").get_data(as_text=True)  # router path
        assert c.get("/assets/app.js").get_data(as_text=True) == "console.log(1)"
        assert "outside" not in c.get("/../secret.txt").get_data(as_text=True)
        assert c.get("/api/nope").status_code == 404  # the API keeps its own 404
        assert c.get("/api/stats").status_code == 200


def test_no_ui_without_a_build(client: FlaskClient) -> None:
    assert client.get("/").status_code == 404
