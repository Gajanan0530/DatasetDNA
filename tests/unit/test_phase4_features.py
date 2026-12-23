"""Tests for eval/phase4_features.py on a tiny store built from synthetic recipes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmark.recipes import PairRecipe
from datasetdna.index.store import SketchStore
from eval import phase3_corpus as pc
from tests.owner import import_owner_module
from tests.unit.test_phase3_corpus import load, ref

ts = import_owner_module("datasetdna.fingerprint.table_sketch")
cm = import_owner_module("datasetdna.align.column_matcher")
pf = import_owner_module("datasetdna.features.pair_features")
from eval import phase4_features as f4  # noqa: E402  (needs the owner modules above)


def _pairs() -> list[PairRecipe]:
    parent = ref()
    child = ref(("sample_rows", {"frac": 0.5}))
    sib = ref(("sample_rows", {"frac": 0.4}), seed=8)
    other = ref(seed=99, false_friend=True, false_friend_method="quantile-v2")
    return [
        PairRecipe(
            pair_id="p1",
            kind="parent_child",
            edge="PARENT_OF",
            a=parent,
            b=child,
            family_ids=[],
            labels=["ROW_SUBSET"],
        ),
        PairRecipe(pair_id="p2", kind="sibling", edge="SIBLING", a=child, b=sib, family_ids=[]),
        PairRecipe(
            pair_id="p3", kind="false_friend", edge="UNRELATED", a=parent, b=other, family_ids=[]
        ),
    ]


@pytest.fixture
def store(tmp_path: Path) -> Path:
    out = pc.build_group(_pairs(), load, "salt", ts.D3)
    assert out.failed == []
    path = tmp_path / "s.sqlite"
    with SketchStore(path) as s:
        for key, sk in out.sketches.items():
            s.put(key, sk, out.meta[key])
    return path


def test_pair_row_matches_pair_features_in_recipe_orientation(store: Path) -> None:
    pair = _pairs()[0]
    with SketchStore(store) as s:
        row = f4.pair_row(s, pair)
        a, b = s.get(pair.a.key()), s.get(pair.b.key())
    want = pf.pair_features(a, b, cm.match_columns(b, a), cm.match_columns(a, b))
    assert len(row) == len(pf.FEATURE_NAMES)
    np.testing.assert_array_equal(np.array(row), np.array(list(want.values())))


@pytest.mark.parametrize("workers", [1, 2])
def test_build_and_load(store: Path, tmp_path: Path, workers: int) -> None:
    pairs = _pairs()
    cache = tmp_path / "cache"
    assert f4.build(store, pairs, cache, workers=workers) == 3
    fs = f4.load_dataset(pairs, cache)
    assert fs.pair_ids == ["p1", "p2", "p3"]
    assert fs.x.shape == (3, len(pf.FEATURE_NAMES))
    assert fs.edge == ["PARENT_OF", "SIBLING", "UNRELATED"]
    assert fs.labels == [frozenset({"ROW_SUBSET"}), frozenset(), frozenset()]
    assert fs.groups == ["fake:1"] * 3
    with SketchStore(store) as s:
        np.testing.assert_array_equal(fs.x[0], np.array(f4.pair_row(s, pairs[0])))


def test_build_resumes_without_redoing(store: Path, tmp_path: Path) -> None:
    pairs = _pairs()
    cache = tmp_path / "cache"
    assert f4.build(store, pairs[:1], cache) == 1
    assert f4.build(store, pairs, cache) == 2
    assert f4.build(store, pairs, cache) == 0
    lines = (cache / "rows.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_nan_round_trips_through_cache(store: Path, tmp_path: Path) -> None:
    pairs = _pairs()
    cache = tmp_path / "cache"
    f4.build(store, pairs, cache)
    with SketchStore(store) as s:
        direct = np.array([f4.pair_row(s, p) for p in pairs])
    fs = f4.load_dataset(pairs, cache)
    np.testing.assert_array_equal(np.isnan(fs.x), np.isnan(direct))
    np.testing.assert_array_equal(fs.x[~np.isnan(direct)], direct[~np.isnan(direct)])
    raw = [json.loads(line) for line in (cache / "rows.jsonl").read_text().splitlines()]
    assert all(v is None or math.isfinite(v) for r in raw for v in r["row"])


def test_cache_for_other_feature_list_is_refused(store: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    f4.build(store, _pairs(), cache)
    meta = json.loads((cache / "meta.json").read_text())
    meta["names_hash"] = "0" * 16
    (cache / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(RuntimeError):
        f4.read_cache(cache)


def test_load_refuses_missing_rows(store: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    f4.build(store, _pairs()[:2], cache)
    with pytest.raises(RuntimeError):
        f4.load_dataset(_pairs(), cache)


def test_summary_holds_aggregates_only(store: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    f4.build(store, _pairs(), cache)
    s = f4.summarize(f4.load_dataset(_pairs(), cache), [0.1, 0.2, 0.3])
    assert s["n_pairs"] == 3 and s["n_groups"] == 1
    assert set(s["nan_share_by_group"]) == set(pf.GROUPS)
    assert s["timing_seconds_per_pair"]["median"] == 0.2
    text = json.dumps(s)
    assert "fake:1" not in text and "p1" not in text
