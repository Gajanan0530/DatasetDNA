"""Tests for eval/fingerprint_experiment.py (the Phase 2 experiment harness).

Small synthetic tables only. No network, no data cache.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import datasetdna.fingerprint.column_sketch as cs
import datasetdna.fingerprint.row_sketch as rs
import datasetdna.fingerprint.table_sketch as ts
from benchmark.recipes import PairRecipe, TableRef
from datasetdna.canonical.canonicalize import canonicalize
from datasetdna.fingerprint.column_sketch import SketchMethod, estimate_containment, value_sketch
from datasetdna.fingerprint.hashing import hash_column
from eval import fingerprint_experiment as fx

SALT = "datasetdna-test-salt"


def frame(n: int, seed: int, offset: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "row_id": np.arange(offset, offset + n),
            "price": np.round(rng.uniform(0, 1000, n), 3),
            "city": rng.choice([f"c{i}" for i in range(40)], n),
            "flag": rng.choice(["y", "n"], n),
        }
    )


def pair(kind: str = "parent_child", edge: str = "PARENT_OF") -> PairRecipe:
    ref = TableRef(base_id="synthetic:1", root_seed=1)
    return PairRecipe.model_validate(
        {"pair_id": "p1", "kind": kind, "edge": edge, "a": ref, "b": ref, "family_ids": ["f"]}
    )


@pytest.fixture(scope="module")
def parent_df() -> pd.DataFrame:
    return frame(3000, seed=1)


@pytest.fixture(scope="module")
def parent(parent_df: pd.DataFrame) -> fx.TableEntry:
    return fx.build_entry(parent_df, SALT)


# --------------------------------------------------------------------------- sketches


def test_shared_build_gives_the_same_sketches_as_plain_calls(parent_df: pd.DataFrame) -> None:
    table = canonicalize(parent_df.head(800))
    shared = fx.sketch_all(table, SALT)
    for (name, kib), got in shared.items():
        settings = dataclasses.replace(fx.DESIGNS[name], budget_bytes=kib * 1024)
        assert got == ts.sketch_table(table, salt=SALT, settings=settings)


PATCHED = [
    (ts, "_full_columns"),
    (ts, "_compute_row_data"),
    (cs, "hash_column"),
    (cs, "hash_column_rounded"),
    (rs, "hash_column"),
    (rs, "anchor_hashes"),
]


def test_shared_build_restores_the_owner_helpers(parent_df: pd.DataFrame) -> None:
    before = [fx._attr(m, n) for m, n in PATCHED]
    fx.sketch_all(canonicalize(parent_df.head(50)), SALT)
    assert [fx._attr(m, n) for m, n in PATCHED] == before


def test_each_column_is_hashed_once_across_designs(
    parent_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real = fx._attr(cs, "hash_column")

    def counting(values: pd.Series, salt: str) -> np.ndarray:
        calls.append(str(values.name))
        result: np.ndarray = real(values, salt)
        return result

    monkeypatch.setattr(cs, "hash_column", counting)
    monkeypatch.setattr(rs, "hash_column", counting)
    table = canonicalize(parent_df.head(200))
    fx.sketch_all(table, SALT)
    assert sorted(calls) == sorted(table.data.columns)


def test_shared_build_restores_helpers_on_error() -> None:
    before = ts._full_columns
    with pytest.raises(RuntimeError), fx._share_budget_free_work():
        raise RuntimeError("boom")
    assert ts._full_columns is before


def test_every_config_is_sketched(parent: fx.TableEntry) -> None:
    assert set(parent.sketches) == set(fx.configs())
    assert len(fx.configs()) == len(fx.DESIGNS) * len(fx.BUDGETS_KIB)


@pytest.mark.parametrize("method", list(SketchMethod))
def test_compare_at_common_k_matches_building_at_the_smaller_k(method: SketchMethod) -> None:
    a = pd.Series(np.arange(0, 3000))
    b = pd.Series(np.arange(1000, 5000))
    ha, hb = hash_column(a, SALT), hash_column(b, SALT)
    big_a, small_b = value_sketch(ha, method, 128), value_sketch(hb, method, 16)
    direct = estimate_containment(value_sketch(ha, method, 16), small_b)
    assert fx.compare_at_common_k(big_a, small_b) == direct


def test_truncate_is_a_no_op_when_already_small() -> None:
    vs = value_sketch(hash_column(pd.Series([1, 2, 3]), SALT), SketchMethod.BOTTOMK, 8)
    assert fx.truncate(vs, 8) is vs
    assert fx.truncate(vs, 100) is vs
    assert fx.truncate(vs, 2).k == 2


# --------------------------------------------------------------------------- oracle


def test_containment_truth() -> None:
    def arr(*xs: int) -> np.ndarray:
        return np.array(xs, dtype=np.uint64)

    assert fx.containment(arr(1, 2, 3, 4), arr(1, 2, 9)) == 0.5
    assert fx.containment(arr(), arr(1)) == 0.0


def test_row_subset_has_full_truth_and_close_estimates(
    parent_df: pd.DataFrame, parent: fx.TableEntry
) -> None:
    child = fx.build_entry(parent_df.sample(600, random_state=3), SALT)
    cols, rows = fx.evaluate_pair(pair(), child, parent)
    assert cols and rows
    for r in cols:
        assert r["true_exact"] == 1.0
        assert r["true_best_full"] == 1.0
        assert r["est_exact"] >= 0.75
    for r in rows:
        assert r["true_row"] == 1.0
        assert r["design"] in ("D2", "D3")  # D1 has no row sketch
    assert {r["design"] for r in cols} == set(fx.DESIGNS)


def test_rounded_child_is_found_only_through_the_ladder(
    parent_df: pd.DataFrame, parent: fx.TableEntry
) -> None:
    child_df = parent_df.head(1500).copy()
    child_df["price"] = child_df["price"].round(1)
    child = fx.build_entry(child_df, SALT)
    cols, rows = fx.evaluate_pair(pair(), child, parent)
    price = [r for r in cols if r["numeric"] and r["true_exact"] < 0.5]
    assert price, "rounding should hide most exact matches"
    for r in price:
        # pandas rounds ties to even, round_to_step away from zero: a few ties differ
        assert r["true_best_full"] >= 0.99
        if r["design"] != "D1" and r["budget_kib"] == 128:
            assert r["levels_avail"] > 0
            assert r["est_best"] > r["est_exact"]
    # price joins the row key as a coarse column, so the row truth stays high
    assert rows and all(r["n_coarse"] == 1 and r["true_row"] >= 0.99 for r in rows)


def test_unrelated_tables_have_low_truth(parent: fx.TableEntry) -> None:
    other_df = frame(2000, seed=99)
    other_df["price"] += 5000.0  # disjoint from the parent's 0..1000
    other = fx.build_entry(other_df, SALT)
    cols, _ = fx.evaluate_pair(pair("unrelated", "UNRELATED"), other, parent)
    disjoint = [r for r in cols if r["true_exact"] == 0.0]
    assert disjoint
    for r in disjoint:
        assert r["est_exact"] <= 0.1


def test_coarse_rows_use_two_significant_figures(parent: fx.TableEntry) -> None:
    hashes = parent.coarse_row_hashes("price")
    values = parent.table.data["price"]
    # rows equal after 2-significant-figure rounding share a coarse hash
    a, b = 123.4, 124.9
    rows_a = np.flatnonzero(np.isclose(values.to_numpy(dtype=float), a))
    rows_b = np.flatnonzero(np.isclose(values.to_numpy(dtype=float), b))
    if rows_a.size and rows_b.size:
        assert hashes[rows_a[0]] == hashes[rows_b[0]]
    assert len(set(hashes.tolist())) < len(set(parent.exact_row_hashes("price").tolist()))


def test_size_bucket_edges() -> None:
    assert fx.size_bucket(0.005) == "[0,0.01)"
    assert fx.size_bucket(0.01) == "[0.01,0.1)"
    assert fx.size_bucket(0.7) == "[0.5,1)"
    assert fx.size_bucket(1.0) == ">=1"


# --------------------------------------------------------------------------- aggregation


def test_error_stats() -> None:
    s = fx.error_stats([0.5, 1.0], [0.5, 0.8])
    assert s["n"] == 2
    assert s["mae"] == pytest.approx(0.1)
    assert s["bias"] == pytest.approx(0.1)
    assert fx.error_stats([], []) == {"n": 0}


def test_result_holds_no_names_values_or_hashes(
    parent_df: pd.DataFrame, parent: fx.TableEntry
) -> None:
    df = parent_df.rename(columns={"city": "secret_column_name"})
    entry = fx.build_entry(df, SALT)
    child = fx.build_entry(df.head(400), SALT)
    cols, rows = fx.evaluate_pair(pair(), child, entry)
    result = fx.GroupResult(columns=cols, rows=rows, tables=fx.table_records("t1", entry))
    text = json.dumps(fx.aggregate(fx.merge([result])))
    assert "secret_column_name" not in text
    assert "c17" not in text  # a raw cell value
    assert SALT not in text
    some_hash = str(int(entry.exact_set("price")[0]))
    assert some_hash not in text


def test_merge_counts_each_table_once(parent: fx.TableEntry) -> None:
    t = fx.table_records("t1", parent)
    merged = fx.merge([fx.GroupResult(tables=t), fx.GroupResult(tables=t)])
    assert len(merged.tables) == len(t)


def test_run_group_records_failures_and_builds_each_table_once(
    parent_df: pd.DataFrame,
) -> None:
    calls: list[str] = []

    def load(base_id: str) -> pd.DataFrame:
        calls.append(base_id)
        if base_id == "broken":
            raise FileNotFoundError(base_id)
        return parent_df.head(300)

    good = pair()
    bad = pair().model_copy(update={"pair_id": "p2", "a": TableRef(base_id="broken", root_seed=1)})
    out = fx.run_group([good, bad], SALT, load)
    assert out.failed == ["p2"]
    assert out.columns
    # a and b of the good pair are the same recipe, so one build
    assert calls.count("synthetic:1") == 1
    assert len(out.sketch_seconds) == 1


def test_experiment_never_reads_the_test_split() -> None:
    assert "test" not in fx.SPLITS_USED
    pairs = fx.load_pairs(limit=50)
    assert pairs and all(p.split in ("train", "val") for p in pairs)


def test_group_pairs_keeps_every_pair_once() -> None:
    pairs = fx.load_pairs(limit=200)
    groups = fx.group_pairs(pairs)
    flat = [p.pair_id for g in groups for p in g]
    assert sorted(flat) == sorted(p.pair_id for p in pairs)
    for g in groups:
        assert len({p.a.base_id for p in g}) == 1


def test_checkpoints_let_a_run_resume(
    parent_df: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def load(base_id: str) -> pd.DataFrame:
        calls.append(base_id)
        return parent_df.head(200)

    monkeypatch.setitem(fx._WORKER, "salt", SALT)
    monkeypatch.setitem(fx._WORKER, "load", load)
    first = fx._run_group_in_worker(([pair()], tmp_path))
    assert fx.group_file(tmp_path, [pair()]).exists()
    second = fx._run_group_in_worker(([pair()], tmp_path))
    assert len(calls) == 1  # the second run read the checkpoint
    assert second.columns == first.columns
    assert second.tables == first.tables
    # a checkpoint for a different set of pairs is not reused
    other = pair().model_copy(update={"pair_id": "p9"})
    fx._run_group_in_worker(([other], tmp_path))
    assert len(calls) == 2


def test_row_truth_counts_matching_rows(parent_df: pd.DataFrame) -> None:
    parent = fx.build_entry(parent_df.head(1000), SALT)
    child_df = pd.concat([parent_df.head(300), frame(100, seed=5).assign(price=-1.0)])
    child = fx.build_entry(child_df, SALT)
    got = fx.row_containment(child, parent, ["price", "city"], coarse=set())
    assert got == pytest.approx(300 / 400)


def test_a_low_cardinality_only_key_gives_no_row_truth(
    parent_df: pd.DataFrame, parent: fx.TableEntry
) -> None:
    child = fx.build_entry(parent_df[["flag"]].head(500), SALT)
    _, rows = fx.evaluate_pair(pair(), child, parent)
    assert rows
    for r in rows:
        assert r["key_status"] == "low_cardinality_only"
        assert r["true_row"] is None and r["est_row"] is None
    stats = fx.aggregate(fx.GroupResult(rows=rows))["per_config"]["D3/32"]["row_containment"]
    assert stats["key_status_counts"] == {"low_cardinality_only": 1}
    assert stats["all_pairs"] == {"n": 0}
