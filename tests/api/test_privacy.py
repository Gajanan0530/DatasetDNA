"""The spec's privacy test for the API: scan every response, and assert that no text cell
value, and no row-level tuple (two or more cell values from the same row), appears, and
that no sketch hash is returned. No network."""

from __future__ import annotations

import io
import itertools
import json
import math
from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest
from flask.testing import FlaskClient

from datasetdna.api import upload
from datasetdna.config import Settings
from datasetdna.crawl import audit
from datasetdna.crawl.crawler import sketch_frame
from datasetdna.index.store import sketch_to_json
from tests.integration.crawl_helpers import SENTINEL, hub_tables


def leaves(obj: Any) -> Iterator[str]:
    """Every key and scalar in a JSON document, as text."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from leaves(v)
    elif obj is not None:
        yield str(obj)


def cell_tokens(value: Any) -> str | None:
    """A cell worth matching exactly: text, or a float that is not a whole number."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, float) and not value.is_integer():
        return repr(value)
    return None  # whole numbers collide with counts and sizes


def every_response(client: FlaskClient) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []

    def get(url: str) -> Any:
        r = client.get(url)
        assert r.status_code in (200, 404)
        out.append((url, r.get_json()))
        return r.get_json()

    get("/api/health")
    get("/api/stats")
    get("/api/openapi.json")
    ids = [d["id"] for d in get("/api/datasets?limit=200")["items"]]
    families = set()
    for t in ids:
        families.add(get(f"/api/datasets/{t}")["family_id"])
        get(f"/api/datasets/{t}/relatives")
    for a, b in itertools.combinations(ids, 2):
        get(f"/api/edges/{a}/{b}")
    for f in families - {None}:
        get(f"/api/families/{f}")
    get("/api/graph")
    b = hub_tables()["b"]
    r = client.post(
        "/api/lookup",
        data={"file": (io.BytesIO(b.to_csv(index=False).encode()), "b.csv")},
        content_type="multipart/form-data",
    )
    out.append(("lookup file", r.get_json()))
    r = client.post("/api/lookup", json=upload.sketch_file(sketch_frame(b, Settings())))
    out.append(("lookup sketch", r.get_json()))
    return out


@pytest.fixture(scope="module")
def responses(index_dir: Any, tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, Any]]:
    from datasetdna.api.app import ApiConfig, create_app
    from tests.integration.crawl_helpers import FakeScorer

    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=index_dir,
            scorer=FakeScorer(),
            tmp_root=tmp_path_factory.mktemp("up"),
        )
    )
    with app.test_client() as c:
        return every_response(c)


def test_responses_were_collected(responses: list[tuple[str, Any]]) -> None:
    urls = [u for u, _ in responses]
    assert any(u.startswith("/api/edges/") for u in urls) and "lookup file" in urls
    assert all(body is not None for _, body in responses)


def test_no_text_cell_value_in_any_response(responses: list[tuple[str, Any]]) -> None:
    needles: set[str] = set()
    for df in hub_tables().values():
        needles |= audit.collect_needles(df)
    assert any(SENTINEL in n for n in needles)
    for url, body in responses:
        text = json.dumps(body)
        hits = [n for n in needles if n in text]
        assert not hits, f"{url} contains a cell value"


def test_no_row_level_tuple_in_any_response(responses: list[tuple[str, Any]]) -> None:
    rows: list[set[str]] = []
    for df in hub_tables().values():
        for rec in df.itertuples(index=False):
            toks = {t for v in rec if (t := cell_tokens(v)) is not None}
            if len(toks) >= 2:
                rows.append(toks)
    assert rows
    for url, body in responses:
        seen = set(leaves(body))
        for toks in rows:
            assert len(toks & seen) < 2, f"{url} holds two cells of one row"


def test_no_sketch_hash_in_any_response(responses: list[tuple[str, Any]]) -> None:
    hashes: set[str] = set()
    for df in hub_tables().values():
        sk = json.loads(sketch_to_json(sketch_frame(df, Settings())))
        for col in sk["columns"]:
            for v in leaves(col):
                if v.isdigit() and len(v) >= 12:  # 64-bit hashes, not counts
                    hashes.add(v)
    assert hashes
    for url, body in responses:
        assert not (hashes & set(leaves(body))), f"{url} returns a sketch hash"


def test_row_tuple_check_would_catch_a_leak() -> None:
    df = hub_tables()["a"]
    rec = next(df.itertuples(index=False))
    toks = {t for v in rec if (t := cell_tokens(v)) is not None}
    leaked = {"evidence": sorted(toks)}
    assert len(toks & set(leaves(leaked))) >= 2


def test_values_with_text_cells_exist() -> None:
    assert pd.api.types.is_string_dtype(hub_tables()["a"]["secret"].dtype)
