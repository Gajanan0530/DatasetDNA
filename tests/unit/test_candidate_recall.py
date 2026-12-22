"""Tests for eval/candidate_recall.py on a tiny store built from synthetic recipes."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.recipes import PairRecipe
from datasetdna.index.store import SketchStore
from eval import candidate_recall as cr
from eval import phase3_corpus as pc
from tests.owner import import_owner_module
from tests.unit.test_phase3_corpus import load, ref

ts = import_owner_module("datasetdna.fingerprint.table_sketch")
import_owner_module("datasetdna.index.lsh")


def test_ratio_bucket_edges() -> None:
    assert cr.ratio_bucket(0.005) == "[0, 0.01)"
    assert cr.ratio_bucket(0.01) == "[0.01, 0.1)"
    assert cr.ratio_bucket(0.7) == "[0.5, 1)"
    assert cr.ratio_bucket(1.0) == ">= 1"
    assert cr.ratio_bucket(2.5) == ">= 1"


def test_summarize_counts_unscored_as_misses() -> None:
    s = cr.summarize([1, 3, None, 30])
    assert s["n"] == 4
    assert s["recall@1"] == 0.25
    assert s["recall@5"] == 0.5
    assert s["recall@50"] == 0.75
    assert s["share_not_scored"] == 0.25
    assert s["mrr"] == pytest.approx(round((1 + 1 / 3 + 1 / 30) / 4, 4))
    assert cr.summarize([]) == {"n": 0}


def _pairs() -> list[PairRecipe]:
    parent = ref()
    child = ref(("sample_rows", {"frac": 0.5}))
    other = ref(seed=99, false_friend=True, false_friend_method="quantile-v2")
    return [
        PairRecipe(
            pair_id="p1", kind="parent_child", edge="PARENT_OF", a=parent, b=child, family_ids=[]
        ),
        PairRecipe(
            pair_id="p2", kind="false_friend", edge="UNRELATED", a=parent, b=other, family_ids=[]
        ),
    ]


def test_evaluate_finds_parent_and_reports_no_names(tmp_path: Path) -> None:
    pairs = _pairs()
    out = pc.build_group(pairs, load, "salt", ts.D3)
    assert out.failed == []
    with SketchStore(tmp_path / "s.sqlite") as store:
        for key, sk in out.sketches.items():
            store.put(key, sk, out.meta[key])
        result = cr.evaluate(store, pairs, failed=set())
    assert result["n_tables_indexed"] == 3  # the hidden copy is not indexed
    assert result["n_queries"] == 1
    assert result["overall"]["recall@1"] == 1.0
    assert result["hidden_names"]["hidden"]["n"] == 1
    assert result["false_friend_real_table_rank"]["n"] == 1
    assert set(result["by_kind"]) == {"parent_child"}
    text = repr(result)
    for leak in ("fake:1", "red", "green", "x", "y"):
        assert f"'{leak}'" not in text


def test_evaluate_skips_failed_pairs(tmp_path: Path) -> None:
    pairs = _pairs()
    out = pc.build_group(pairs, load, "salt", ts.D3)
    with SketchStore(tmp_path / "s.sqlite") as store:
        for key, sk in out.sketches.items():
            store.put(key, sk, out.meta[key])
        result = cr.evaluate(store, pairs, failed={"p1"})
    assert result["n_queries"] == 0


def test_pairs_without_sketch_are_counted(tmp_path: Path) -> None:
    with SketchStore(tmp_path / "empty.sqlite") as store:
        result = cr.evaluate(store, _pairs(), failed=set())
    assert result["n_queries"] == 0
    assert result["pairs_skipped_no_sketch"] == {"n_pairs": 2, "n_bases": 1}


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_parallel_queries_give_the_same_result(tmp_path: Path) -> None:
    pairs = _pairs()
    out = pc.build_group(pairs, load, "salt", ts.D3)
    with SketchStore(tmp_path / "s.sqlite") as store:
        for key, sk in out.sketches.items():
            store.put(key, sk, out.meta[key])
        one = cr.evaluate(store, pairs, failed=set(), workers=1)
        two = cr.evaluate(store, pairs, failed=set(), workers=2)
    for r in (one, two):
        r.pop("timing_seconds")
    assert one == two


def test_falls_back_to_one_process_without_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows offers only "spawn"; the run must still work there.
    monkeypatch.setattr(cr, "get_all_start_methods", lambda: ["spawn"])
    monkeypatch.setattr(cr, "get_context", lambda *_: pytest.fail("must not start a pool"))
    pairs = _pairs()
    out = pc.build_group(pairs, load, "salt", ts.D3)
    with SketchStore(tmp_path / "s.sqlite") as store:
        for key, sk in out.sketches.items():
            store.put(key, sk, out.meta[key])
        result = cr.evaluate(store, pairs, failed=set(), workers=3)
    assert result["n_queries"] == 1
