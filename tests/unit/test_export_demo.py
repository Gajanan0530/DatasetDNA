"""Tests for the read-only demo's exporter (eval/export_demo.py, D-086)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datasetdna.index.store import SketchStore
from eval import export_demo as ed
from tests.e2e.fixture_server import build


@pytest.fixture(scope="module")
def index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("demo") / "index"
    build(folder, "normal")  # the e2e fixture: four CC0 tables, scripted verdicts
    return folder


def test_file_ids_match_the_frontend_rule() -> None:
    # web/src/api.ts fileId: every ":" and "/" becomes "_".
    assert ed.file_id("openml:62") == "openml_62"
    assert ed.file_id("fam:openml:6/x") == "fam_openml_6_x"


def test_every_page_and_every_scored_pair_is_exported(index: Path, tmp_path: Path) -> None:
    files = ed.collect(index)
    ids = [d["id"] for d in files["datasets.json"]["items"]]
    assert len(ids) == 4
    for t in ids:
        assert f"datasets/{ed.file_id(t)}.json" in files
        assert f"relatives/{ed.file_id(t)}.json" in files
    edges = [k for k in files if k.startswith("edges/")]
    assert len(edges) == 6  # every pair of the four tables was scored
    assert files["stats.json"]["feedback"] == 0
    total = ed.write(files, tmp_path / "out")
    assert total == sum(p.stat().st_size for p in (tmp_path / "out").rglob("*") if p.is_file())
    again = ed.write(ed.collect(index), tmp_path / "again")
    assert again == total
    for p in (tmp_path / "out").rglob("*.json"):  # the same bytes on a second export
        assert p.read_bytes() == (tmp_path / "again" / p.relative_to(tmp_path / "out")).read_bytes()


def test_a_table_with_a_licence_the_release_leaves_out_is_refused(
    index: Path, tmp_path: Path
) -> None:
    import shutil

    copy = tmp_path / "index"
    shutil.copytree(index, copy)
    with SketchStore(copy / "sketches.sqlite") as st:
        sk = st.get("fake:loner")
        meta = dict(st.meta("fake:loner"))
        meta["licence"] = "GPL-1"
        st.put("fake:loner", sk, meta)
    with pytest.raises(ed.DemoExportError, match="licence"):
        ed.collect(copy)


def test_the_size_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ed, "MAX_BYTES", 10)
    with pytest.raises(ed.DemoExportError, match="cap"):
        ed.write({"a.json": {"k": "a value longer than ten bytes"}}, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_committed_demo_files_parse() -> None:
    root = ed.DEFAULT_OUT
    listing = json.loads((root / "datasets.json").read_text(encoding="utf-8"))
    assert listing["total"] == len(listing["items"])
    for d in listing["items"]:
        assert (root / "datasets" / f"{ed.file_id(d['id'])}.json").is_file()
