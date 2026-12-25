"""Golden example, Phase 9: the exit gate through the API, end to end.

The golden tables A, B, D and E are sketched into an index; the frozen model scores the
candidate pairs and the owner's `build_dag` and `build_families` build the graph, with
the golden upload years as dates (as in Phase 7, D-062; the false friend C stays out).
Then the API must answer:

1. ``GET /api/families/<A's family>``: A is the root, B and D are its children.
2. ``GET /api/datasets/B/relatives``: A is B's parent, D is B's sibling.
3. ``POST /api/lookup`` with B's file, and with B's local sketch, against an index without
   B: A comes back as the parent, D as a sibling, and nothing is kept.

Needs the frozen bundle (gitignored); skipped where it is missing, as on CI.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from datasetdna.api import schemas as s
from datasetdna.api import service
from datasetdna.api.app import ApiConfig, create_app
from datasetdna.api.upload import sketch_file
from datasetdna.config import Settings
from datasetdna.crawl.crawler import sketch_frame
from datasetdna.graph import pipeline as gp
from datasetdna.graph.schema import Graph
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gb = import_owner_module("datasetdna.graph.builder")
gf = import_owner_module("datasetdna.graph.families")

from tests.golden.test_golden_phase4 import SALT, bundle  # noqa: E402, F401  (bundle fixture)

SETTINGS = Settings(index_salt=SALT)


def make_index(folder: Path, names: list[str], golden: Any, model: Any) -> None:
    folder.mkdir(parents=True)
    with SketchStore(folder / "sketches.sqlite") as st, GraphStore(folder / "graph.sqlite") as g:
        for n in names:
            df = golden.tables[n]
            st.put(
                n,
                sketch_frame(df, SETTINGS),
                {
                    "name": f"golden {n}",
                    "hub": "golden",
                    "n_rows": len(df),
                    "n_cols": df.shape[1],
                    "upload_date": f"{golden.upload_year[n]}-06-01",
                },
            )
        edges = gp.score_edges(model, dict(st.items()), gp.candidate_pairs(st))
        g.put_edges(edges)
        dag = gb.build_dag(gp.nodes_from_store(st), edges)
        g.save_graph(Graph.combine(dag, gf.build_families(dag)))


def digest(folder: Path) -> str:
    return hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(folder.glob("*.sqlite")))
    ).hexdigest()


@pytest.fixture(scope="module")
def golden() -> Any:
    return build_golden()


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory, golden: Any, bundle: Any) -> Any:  # noqa: F811
    folder = tmp_path_factory.mktemp("g9") / "full"
    make_index(folder, ["A", "B", "D", "E"], golden, bundle)
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=folder,
            scorer=lambda sk, pairs: gp.score_edges(bundle, sk, pairs),
            settings=SETTINGS,
            tmp_root=folder.parent / "up",
        )
    )
    return app.test_client()


@pytest.fixture(scope="module")
def without_b(tmp_path_factory: pytest.TempPathFactory, golden: Any, bundle: Any) -> Any:  # noqa: F811
    folder = tmp_path_factory.mktemp("g9") / "no_b"
    make_index(folder, ["A", "D", "E"], golden, bundle)
    tmp_root = folder.parent / "up"
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=folder,
            scorer=lambda sk, pairs: gp.score_edges(bundle, sk, pairs),
            settings=SETTINGS,
            tmp_root=tmp_root,
        )
    )
    return app.test_client(), folder, tmp_root


def get(client: Any, url: str, model: Any) -> Any:
    r = client.get(url)
    assert r.status_code == 200, r.get_json()
    return model.model_validate(r.get_json())


def test_family_tree_through_the_api(full: Any) -> None:
    fam = get(full, "/api/datasets/A", s.DatasetOut).family_id
    f = get(full, f"/api/families/{fam}", s.FamilyOut)
    assert f.roots == ["A"] and f.has_clear_root
    assert {(p.parent, p.child) for p in f.parents} == {("A", "B"), ("A", "D")}
    assert {(x.a, x.b) for x in f.siblings} == {("B", "D")}


def test_relatives_and_evidence_of_b(full: Any) -> None:
    rel = get(full, "/api/datasets/B/relatives", s.RelativesOut)
    assert [x.id for x in rel.parents] == ["A"] and [x.id for x in rel.siblings] == ["D"]
    e = get(full, "/api/edges/A/B", s.EdgeOut)
    assert (e.parent, e.child) == ("A", "B") and e.in_graph == "parent_link"
    assert e.columns is not None and e.columns.orientation == "decided"
    assert {"age", "income"} <= {p.child for p in e.columns.pairs}


def check_lookup(out: s.LookupOut) -> None:
    assert out.n_rows == 600
    assert [x.id for x in out.relatives.parents] == ["A"]
    assert [x.id for x in out.relatives.siblings] == ["D"]


def test_lookup_with_b_as_a_file(without_b: Any, golden: Any) -> None:
    client, folder, tmp_root = without_b
    before = digest(folder)
    body = golden.tables["B"].to_csv(index=False).encode()
    r = client.post(
        "/api/lookup",
        data={"file": (io.BytesIO(body), "b.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    check_lookup(s.LookupOut.model_validate(r.get_json()))
    assert digest(folder) == before and not any(p.is_file() for p in tmp_root.rglob("*"))


def test_lookup_with_b_as_a_local_sketch(without_b: Any, golden: Any) -> None:
    client, _, _ = without_b
    r = client.post("/api/lookup", json=sketch_file(sketch_frame(golden.tables["B"], SETTINGS)))
    assert r.status_code == 200, r.get_json()
    out = s.LookupOut.model_validate(r.get_json())
    assert out.source == "sketch" and out.id == service.UPLOAD_ID
    check_lookup(out)
