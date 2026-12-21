"""Tests for eval/transform_detection.py on a tiny store built from synthetic recipes."""

from __future__ import annotations

from pathlib import Path

from benchmark.recipes import PairRecipe
from datasetdna.index.store import SketchStore
from eval import phase3_corpus as pc
from tests.owner import import_owner_module
from tests.unit.test_phase3_corpus import load, ref

ts = import_owner_module("datasetdna.fingerprint.table_sketch")
import_owner_module("datasetdna.align.column_matcher")

from eval import transform_detection as td  # noqa: E402


def _store(tmp_path: Path, pairs: list[PairRecipe]) -> tuple[SketchStore, dict[str, object]]:
    out = pc.build_group(pairs, load, "salt", ts.D3)
    assert out.failed == []
    store = SketchStore(tmp_path / "s.sqlite")
    for key, sk in out.sketches.items():
        store.put(key, sk, out.meta[key])
    return store, dict(out.truths)


def test_round_and_drop_are_scored_against_truth(tmp_path: Path) -> None:
    parent = ref()
    child = ref(
        ("round_numeric", {"column": "x", "step": 10.0}), ("drop_columns", {"columns": ["c"]})
    )
    pairs = [
        PairRecipe(
            pair_id="p1", kind="parent_child", edge="PARENT_OF", a=parent, b=child, family_ids=[]
        )
    ]
    store, truths = _store(tmp_path, pairs)
    with store:
        result = td.evaluate(store, pairs, truths)  # type: ignore[arg-type]
    assert result["n_pairs"] == 1
    overall = result["overall"]
    assert overall["n_child_columns"] == 2
    assert overall["partner_accuracy"]["all"] == 1.0
    assert overall["kind_confusion_given_right_partner"]["rounded"] == {"rounded": 1}
    assert overall["kind_confusion_given_right_partner"]["exact"] == {"exact": 1}
    assert overall["parameter_match_given_right_partner"] == {"n": 1, "share": 1.0}
    assert result["dropped_columns"]["precision"] == 1.0
    assert result["dropped_columns"]["recall"] == 1.0
    assert result["share_pairs_fully_right"] == 1.0
    # The hidden copy is mapped back to the truth's names.
    assert result["hidden_names"]["partner_accuracy"]["all"] == 1.0
    for leak in ("'x'", "'y'", "'c'", "fake:1"):
        assert leak not in repr(result)


def test_non_lineage_and_failed_pairs_are_skipped(tmp_path: Path) -> None:
    parent = ref()
    child = ref(("sample_rows", {"frac": 0.5}))
    pairs = [
        PairRecipe(
            pair_id="p1", kind="parent_child", edge="PARENT_OF", a=parent, b=child, family_ids=[]
        ),
        PairRecipe(pair_id="p2", kind="sibling", edge="SIBLING", a=child, b=parent, family_ids=[]),
    ]
    store, truths = _store(tmp_path, pairs)
    with store:
        assert td.evaluate(store, pairs, truths, failed={"p1"})["n_pairs"] == 0  # type: ignore[arg-type]
        assert td.evaluate(store, pairs, truths)["n_pairs"] == 1  # type: ignore[arg-type]


def test_summarize_counts_wrong_partner_and_new() -> None:
    recs = [
        {"truth_kind": "exact", "has_parent": True, "partner_ok": True},
        {"truth_kind": "exact", "has_parent": True, "partner_ok": False},
        {"truth_kind": "new", "has_parent": False, "partner_ok": True},
        {"truth_kind": "new", "has_parent": False, "partner_ok": False},
    ]
    for r, d in zip(recs, ["exact", "scaled", "new", "recoded"], strict=True):
        r["detected"], r["params_ok"] = d, None
    s = td.summarize(recs)
    assert s["partner_accuracy"]["all"] == 0.5
    assert s["new_column_recall"] == {"n": 2, "recall": 0.5}
    assert s["kind_confusion_given_right_partner"] == {"exact": {"exact": 1}}


def test_pairs_without_sketch_or_truth_are_counted(tmp_path: Path) -> None:
    parent = ref()
    child = ref(("sample_rows", {"frac": 0.5}))
    pairs = [
        PairRecipe(
            pair_id="p1", kind="parent_child", edge="PARENT_OF", a=parent, b=child, family_ids=[]
        )
    ]
    with SketchStore(tmp_path / "empty.sqlite") as store:
        result = td.evaluate(store, pairs, {})
    assert result["n_pairs"] == 0
    assert result["pairs_skipped_no_sketch"] == {"n_pairs": 1, "n_bases": 1}
