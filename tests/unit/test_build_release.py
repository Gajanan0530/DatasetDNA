"""Tests for the release package builder (eval/build_release.py, D-081, D-082)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from datasetdna.config import Settings
from datasetdna.crawl.crawler import sketch_frame
from datasetdna.index.store import SketchStore
from eval import build_release as br


@pytest.mark.parametrize(
    ("licence", "basis"),
    [
        ("CC BY 4.0", "publishable_licence"),
        ("CC0: Public Domain", "publishable_licence"),
        ("public domain", "publishable_licence"),
        ("Public", "openml_public_label"),
        ("public", "openml_public_label"),
        ("GPL-1", None),
        ("GPL (>= 2)", None),
        ("Non-commercial scholarly and teaching purposes.", None),
        ("NA", None),
        ("", None),
    ],
)
def test_release_basis(licence: str, basis: str | None) -> None:
    assert br.release_basis(licence) == basis


SENTINEL = "zq_sentinel_cell_value"


@pytest.fixture
def fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    root, cache = tmp_path / "repo", tmp_path / "cache"
    for v in br.BENCHMARKS:
        d = root / "benchmark" / "manifests" / v
        d.mkdir(parents=True)
        (d / "manifest.json").write_text("{}", encoding="utf-8")
    tables = {
        "tables": [
            {"id": "openml:1", "name": "a", "licence": "Public", "sha256": "1" * 64},
            {"id": "openml:2", "name": "b", "licence": "GPL-1", "sha256": "2" * 64},
            {"id": "uci:3", "name": "c", "licence": "CC BY 4.0", "sha256": "3" * 64},
        ]
    }
    for rel in br.REGISTRIES:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        body = tables if rel in br.TABLE_REGISTRIES[:1] else {"tables": []}
        p.write_text(yaml.safe_dump(body), encoding="utf-8")
    df = pd.DataFrame({"x": [1, 2, 3, 4], "label": [SENTINEL, "b", "c", "d"]})
    sk = sketch_frame(df, Settings())
    for name, path in br.stores(cache).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with SketchStore(path) as st:
            for i, base in enumerate(("openml:1", "openml:2", "uci:3")):
                st.put(f"{name}-{i}", sk, {"base_id": base, "n_rows": 4, "n_cols": 2})
            st.put(f"{name}-0:hidden", sk, {"base_id": "openml:1"})
    return root, cache


def test_only_released_bases_have_sketches(fake_repo: tuple[Path, Path], tmp_path: Path) -> None:
    root, cache = fake_repo
    out = tmp_path / "pkg"
    info = br.build(out, cache, root)
    with SketchStore(out / "sketches.sqlite") as st:
        bases = {str(st.meta(t)["base_id"]) for t in st.ids()}
        assert bases == {"openml:1", "uci:3"}
        assert not any(t.endswith(":hidden") for t in st.ids())
    assert info["sketches"] == 6
    assert info["sketches_by_source"]["v2_test"] == {
        "left_out_hidden_copy": 1,
        "left_out_licence": 1,
        "openml_public_label": 1,
        "publishable_licence": 1,
    }
    assert all(info["checks"].values())
    listing = json.loads((out / "tables.json").read_text(encoding="utf-8"))
    assert {t["id"]: t["release_basis"] for t in listing}["openml:2"] is None


def test_no_cell_value_and_a_checkable_manifest(
    fake_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    root, cache = fake_repo
    out = tmp_path / "pkg"
    br.build(out, cache, root)
    for p in out.rglob("*"):
        if p.is_file():
            assert SENTINEL.encode() not in p.read_bytes(), p
    for line in (out / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
