"""Tests for datasetdna/index/store.py (assistant file, D-036)."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

canon = import_owner_module("datasetdna.canonical.canonicalize")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
lsh = import_owner_module("datasetdna.index.lsh")
store_mod = import_owner_module("datasetdna.index.store")

SALT = "datasetdna-test-salt"


@pytest.fixture(scope="module")
def golden() -> Any:
    return build_golden()


@pytest.fixture(scope="module")
def sketches(golden: Any) -> dict[str, Any]:
    out = {}
    for name, df in golden.tables.items():
        out[name] = ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=ts.D3)
    return out


@pytest.mark.parametrize("design", ["D1", "D2", "D3"])
def test_codec_round_trip(golden: Any, design: str) -> None:
    settings = {"D1": ts.D1, "D2": ts.D2, "D3": ts.D3}[design]
    for df in golden.tables.values():
        sk = ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=settings)
        assert store_mod.sketch_from_json(store_mod.sketch_to_json(sk)) == sk


def test_codec_round_trip_tight_budget(golden: Any) -> None:
    tight = replace(ts.D3, budget_bytes=2048)
    sk = ts.sketch_table(canon.canonicalize(golden.tables["A"]), salt=SALT, settings=tight)
    assert store_mod.sketch_from_json(store_mod.sketch_to_json(sk)) == sk


def test_codec_keeps_64_bit_hashes(sketches: dict[str, Any]) -> None:
    sk = sketches["A"]
    back = store_mod.sketch_from_json(store_mod.sketch_to_json(sk))
    biggest = max(max(c.exact.values, default=0) for c in sk.columns)
    assert biggest > 2**53  # beyond float precision: must survive as an exact int
    assert max(max(c.exact.values, default=0) for c in back.columns) == biggest


def test_put_get_and_meta(sketches: dict[str, Any]) -> None:
    with store_mod.SketchStore(":memory:") as st:
        st.put("A", sketches["A"], {"source": "golden", "year": 2019})
        assert st.get("A") == sketches["A"]
        assert st.meta("A") == {"source": "golden", "year": 2019}
        assert "A" in st and "B" not in st and 3 not in st
        assert len(st) == 1


def test_put_replaces(sketches: dict[str, Any]) -> None:
    with store_mod.SketchStore(":memory:") as st:
        st.put("t", sketches["A"])
        st.put("t", sketches["E"], {"v": 2})
        assert len(st) == 1
        assert st.get("t") == sketches["E"]
        assert st.meta("t") == {"v": 2}


def test_missing_and_delete(sketches: dict[str, Any]) -> None:
    with store_mod.SketchStore(":memory:") as st:
        with pytest.raises(KeyError):
            st.get("nope")
        with pytest.raises(KeyError):
            st.meta("nope")
        with pytest.raises(KeyError):
            st.delete("nope")
        st.put("A", sketches["A"])
        st.delete("A")
        assert len(st) == 0 and "A" not in st


def test_meta_must_be_scalar(sketches: dict[str, Any]) -> None:
    with store_mod.SketchStore(":memory:") as st, pytest.raises(TypeError):
        st.put("A", sketches["A"], {"rows": [1, 2, 3]})


def test_ids_sorted_and_items(sketches: dict[str, Any]) -> None:
    with store_mod.SketchStore(":memory:") as st:
        for name in ("E", "A", "C"):
            st.put(name, sketches[name])
        assert st.ids() == ["A", "C", "E"]
        assert [tid for tid, _ in st.items()] == ["A", "C", "E"]
        assert dict(st.items())["C"] == sketches["C"]


def test_persists_across_reopen(tmp_path: Path, sketches: dict[str, Any]) -> None:
    db = tmp_path / "sketches.sqlite"
    with store_mod.SketchStore(db) as st:
        st.put("A", sketches["A"], {"year": 2019})
    with store_mod.SketchStore(db) as st:
        assert st.ids() == ["A"]
        assert st.get("A") == sketches["A"]


def test_rejects_other_format_version(tmp_path: Path, sketches: dict[str, Any]) -> None:
    db = tmp_path / "s.sqlite"
    with store_mod.SketchStore(db) as st:
        st.put("A", sketches["A"])
    conn = sqlite3.connect(db)
    conn.execute("UPDATE sketches SET format_version = 99")
    conn.commit()
    conn.close()
    with store_mod.SketchStore(db) as st, pytest.raises(ValueError):
        st.get("A")


def test_build_index_matches_direct_index(sketches: dict[str, Any]) -> None:
    direct = lsh.CandidateIndex()
    with store_mod.SketchStore(":memory:") as st:
        for name in ("A", "C", "D", "E"):
            st.put(name, sketches[name])
            direct.add(name, sketches[name])
        rebuilt = st.build_index()
    assert len(rebuilt) == len(direct) == 4
    assert rebuilt.query(sketches["B"]) == direct.query(sketches["B"])
    # A is a suspect for B (its sibling D, which also holds rounded incomes, may rank first).
    assert "A" in [s.table_id for s in rebuilt.query(sketches["B"], limit=2)]


def test_store_file_holds_no_raw_text_values(
    tmp_path: Path, golden: Any, sketches: dict[str, Any]
) -> None:
    db = tmp_path / "s.sqlite"
    with store_mod.SketchStore(db) as st:
        for name, sk in sketches.items():
            st.put(name, sk)
    blob = db.read_bytes()
    for df in golden.tables.values():
        for column in df.columns:
            if df[column].dtype == "string" or df[column].dtype == object:
                for value in df[column].dropna().unique():
                    assert str(value).encode() not in blob, (column, value)
