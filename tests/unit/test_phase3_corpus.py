"""Tests for eval/phase3_corpus.py: recipe lineage and column-level truth."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from benchmark.recipes import PairRecipe, SplitPart, StepSpec, TableRef, materialize
from eval import phase3_corpus as pc
from tests.owner import import_owner_module

ts = import_owner_module("datasetdna.fingerprint.table_sketch")


def _base() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 400
    return pd.DataFrame(
        {
            "x": rng.normal(50, 10, n).round(3),
            "y": rng.integers(0, 1000, n),
            "c": pd.Series(rng.choice(["red", "green", "blue"], n), dtype="string"),
        }
    )


def load(_: str) -> pd.DataFrame:
    return _base()


def ref(*steps: tuple[str, dict[str, Any]], seed: int = 7, **kw: Any) -> TableRef:
    return TableRef(
        base_id="fake:1",
        root_seed=3,
        steps=[StepSpec(name=n, params=p) for n, p in steps],
        seed=seed,
        **kw,
    )


@pytest.mark.parametrize(
    "r",
    [
        ref(),
        ref(("round_numeric", {"column": "x", "step": 10.0}), ("drop_columns", {"columns": ["y"]})),
        ref(split=SplitPart(test_frac=0.3, part="test", seed=9)),
        ref(false_friend=True, false_friend_method="quantile-v2"),
        ref(merge_of=[ref(), ref(("sample_rows", {"frac": 0.5}))]),
    ],
)
def test_lineage_table_equals_materialize(r: TableRef) -> None:
    df, lineage = pc.materialize_with_lineage(r, load)
    pd.testing.assert_frame_equal(df, materialize(r, load))
    assert set(lineage) == {str(c) for c in df.columns}


def _truth(parent: TableRef, child: TableRef) -> dict[str, Any]:
    _, lp = pc.materialize_with_lineage(parent, load)
    _, lc = pc.materialize_with_lineage(child, load)
    return pc.pair_truth(lp, lc, merge=child.merge_of is not None)


def test_truth_round_scale_drop_and_new() -> None:
    child = ref(
        ("round_numeric", {"column": "x", "step": 10.0}),
        ("scale_numeric", {"column": "y", "factor": 2.5, "offset": 1.0}),
        ("drop_columns", {"columns": ["c"]}),
        ("add_id_column", {"name": "rid"}),
    )
    t = _truth(ref(), child)
    assert t["columns"]["x"] == {"parent": "x", "kind": "rounded", "params": [{"step": 10.0}]}
    assert t["columns"]["y"] == {
        "parent": "y",
        "kind": "scaled",
        "params": [{"factor": 2.5, "offset": 1.0}],
    }
    assert t["columns"]["rid"]["kind"] == "new" and t["columns"]["rid"]["parent"] is None
    assert t["dropped"] == ["c"]


def test_truth_recode_keeps_no_category_values() -> None:
    t = _truth(ref(), ref(("recode_categories", {"column": "c"})))
    assert t["columns"]["c"] == {"parent": "c", "kind": "recoded", "params": [{}]}
    text = json.dumps(t)
    for value in ("red", "green", "blue", "cat_"):
        assert value not in text


def test_truth_one_hot_and_composite() -> None:
    t = _truth(
        ref(),
        ref(
            ("one_hot", {"column": "c"}),
            ("round_numeric", {"column": "x", "step": 1.0}),
            ("scale_numeric", {"column": "x", "factor": 3.0, "offset": 0.0}),
        ),
    )
    hot = [v for k, v in t["columns"].items() if k.startswith("c")]
    assert len(hot) == 3 and all(v["kind"] == "one_hot" and v["parent"] == "c" for v in hot)
    assert t["columns"]["x"]["kind"] == "composite"
    assert t["columns"]["y"]["kind"] == "exact"
    assert t["dropped"] == []


def test_truth_prefix_parent_uses_remaining_steps() -> None:
    first = ("round_numeric", {"column": "x", "step": 1.0})
    second = ("bin_numeric", {"column": "y", "n_bins": 4, "strategy": "uniform"})
    t = _truth(ref(first), ref(first, second))
    assert t["columns"]["x"]["kind"] == "exact"  # rounding happened before the parent
    assert t["columns"]["y"] == {"parent": "y", "kind": "binned", "params": [{"n_bins": 4.0}]}


def test_truth_merge_is_exact() -> None:
    parent = ref(("sample_rows", {"frac": 0.5}))
    t = _truth(parent, ref(merge_of=[parent, ref(("sample_rows", {"frac": 0.3}), seed=8)]))
    assert {k: v["kind"] for k, v in t["columns"].items()} == {
        "x": "exact",
        "y": "exact",
        "c": "exact",
    }


def test_truth_false_friend_child_is_all_new() -> None:
    t = _truth(ref(), ref(false_friend=True))
    assert {v["kind"] for v in t["columns"].values()} == {"new"}
    assert t["dropped"] == ["c", "x", "y"]


def test_hidden_names_are_seeded_and_uninformative() -> None:
    cols = ["age", "income", "city"]
    a = pc.hidden_names("key1", cols)
    assert a == pc.hidden_names("key1", cols)
    assert sorted(a.values()) == ["h000", "h001", "h002"]
    assert all(not v.startswith(k[:1] + "_") for k, v in a.items())


def test_build_group_stores_sketches_truth_and_hidden_copy() -> None:
    parent = ref()
    child = ref(("round_numeric", {"column": "x", "step": 10.0}))
    pair = PairRecipe(
        pair_id="p1", kind="parent_child", edge="PARENT_OF", a=parent, b=child, family_ids=[]
    )
    sib = PairRecipe(
        pair_id="p2",
        kind="sibling",
        edge="SIBLING",
        a=child,
        b=ref(("sample_rows", {"frac": 0.4})),
        family_ids=[],
    )
    out = pc.build_group([pair, sib], load, "salt", ts.D3)
    assert out.failed == []
    hidden = child.key() + pc.HIDDEN_SUFFIX
    assert set(out.sketches) == {parent.key(), child.key(), hidden, sib.b.key()}
    assert set(out.truths) == {"p1"}
    names = pc.name_map(out.meta[hidden])
    assert sorted(c.name for c in out.sketches[hidden].columns) == sorted(
        names[c.name] for c in out.sketches[child.key()].columns
    )
    # Skipping already-stored tables still yields the truth.
    again = pc.build_group([pair], load, "salt", ts.D3, skip=frozenset(out.sketches))
    assert again.sketches == {} and again.truths == out.truths


def test_reuse_value_hashing_changes_no_sketch() -> None:
    from tests.golden.generate import build_golden

    canon = import_owner_module("datasetdna.canonical.canonicalize")
    tricky = pd.DataFrame(
        {
            "z": [0.0, -0.0, 1.0, -1.5, 2.5, 1e18, 3.0, None] * 30,
            "i": pd.array([0, 1, 1, 2, 10**15, -3, None, 7] * 30, dtype="Int64"),
            "b": [True, False, True, True, False, True, False, True] * 30,
            "s": pd.Series(["1", "1.0", "a", "b", "", "x", "1", "y"] * 30, dtype="string"),
        }
    )
    tables = [*build_golden().tables.values(), tricky]
    plain = [ts.sketch_table(canon.canonicalize(df), salt="s", settings=ts.D3) for df in tables]
    with pc.reuse_value_hashing():
        memo = [ts.sketch_table(canon.canonicalize(df), salt="s", settings=ts.D3) for df in tables]
        again = [ts.sketch_table(canon.canonicalize(df), salt="s", settings=ts.D3) for df in tables]
    assert memo == plain
    assert again == plain
    import datasetdna.fingerprint.hashing as hashing

    assert hashing.hash_value.__module__ == "datasetdna.fingerprint.hashing"  # restored
