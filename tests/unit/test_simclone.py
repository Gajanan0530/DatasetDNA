"""Tests for the SimClone reimplementation (eval/baselines/simclone.py)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from eval.baselines import simclone as sc


def _table(seed: int, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n).round(3),
            "k": rng.integers(0, 50, n),
            "c": rng.choice([f"tok{i}" for i in range(30)], n),
        }
    )


def test_feature_names() -> None:
    assert len(sc.FEATURE_NAMES) == 14
    assert len(set(sc.FEATURE_NAMES)) == 14


def test_identical_tables_score_top_on_every_exact_metric() -> None:
    a = _table(0)
    f = sc.pair_features(a, a)
    for name in ("str_jaccard_row", "str_simhash_row", "str_levenshtein_row", "num_jaccard_row"):
        assert f[name] == pytest.approx(1.0), name
    for name in ("num_mean_row", "num_sd_row", "num_mean_col", "num_sd_col"):
        assert f[name] == pytest.approx(1.0), name


def test_unrelated_tables_score_below_a_copy() -> None:
    a, e = _table(0), _table(99)
    e["c"] = "other" + e["c"]
    e["x"] = e["x"] + 1000.0
    copy, unrelated = sc.pair_features(a, a), sc.pair_features(a, e)
    assert unrelated["str_jaccard_row"] < copy["str_jaccard_row"]
    assert unrelated["num_jaccard_row"] < copy["num_jaccard_row"]
    assert unrelated["str_jaccard_col"] == 0.0


def test_row_cap_picks_the_same_rows_in_both_tables() -> None:
    a = _table(1, n=1000)
    shuffled = a.sample(frac=1.0, random_state=3)
    ta, na = sc.prepare(a)
    tb, nb = sc.prepare(shuffled)
    assert len(ta) == len(tb) == sc.MAX_ROWS

    def key(df: pd.DataFrame) -> list[tuple[str, ...]]:
        return sorted(tuple(str(v) for v in row) for row in df.to_numpy())

    assert key(pd.concat([ta, na], axis=1)) == key(pd.concat([tb, nb], axis=1))
    assert sc.pair_features(a, shuffled)["str_jaccard_row"] == pytest.approx(1.0)


def test_column_cap_and_type_split() -> None:
    wide = pd.DataFrame({f"c{i}": np.arange(5) for i in range(80)})
    wide["s"] = list("abcde")
    txt, num = sc.prepare(wide)
    assert num.shape[1] == sc.MAX_COLS and txt.shape[1] == 0  # "s" is column 81
    mixed = pd.DataFrame({"b": [True, False], "n": [1.0, 2.0], "t": ["u", "v"]})
    txt, num = sc.prepare(mixed)
    assert list(num.columns) == ["n"] and list(txt.columns) == ["b", "t"]


def test_missing_part_pools_to_zero() -> None:
    only_num = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    only_txt = pd.DataFrame({"s": ["a", "b", "c"]})
    f = sc.pair_features(only_num, only_txt)
    assert all(v == 0.0 for v in f.values())


def test_missing_cells_are_left_out() -> None:
    a = pd.DataFrame({"x": [1.0, np.nan, 3.0], "s": ["a", None, "c"]})
    f = sc.pair_features(a, a)
    assert all(np.isfinite(v) for v in f.values())
    assert f["num_jaccard_col"] == pytest.approx(1.0)


def test_mean_top_k() -> None:
    m = np.arange(400, dtype=float).reshape(20, 20)
    assert sc.mean_top_k(m, 10) == pytest.approx(np.mean(np.arange(390, 400)))
    small = np.arange(20, dtype=float).reshape(4, 5)  # smaller side 4: top 4 entries
    assert sc.mean_top_k(small, 10) == pytest.approx(np.mean([16, 17, 18, 19]))
    assert sc.mean_top_k(np.array([[0.2, 0.4]]), 10) == pytest.approx(0.4)
    assert sc.mean_top_k(np.eye(2), 10) == 1.0
    assert sc.mean_top_k(np.zeros((0, 3))) == 0.0


def test_ratio_similarity_edges() -> None:
    x = np.array([2.0, 0.0, np.nan, -1.0])
    y = np.array([2.0, 0.0, 1.0])
    s = sc.ratio_similarity(x, y)
    assert s[0, 0] == 1.0 and s[1, 1] == 1.0
    assert s[2].tolist() == [0.0, 0.0, 0.0]
    assert s[0, 2] == pytest.approx(1 - 1 / 3)
    assert ((s >= 0) & (s <= 1)).all()
    assert s[3, 2] == 0.0  # -1 vs 1: sum 0, values differ


def test_overlap_matrices_by_hand() -> None:
    jac, tr = sc.overlap_matrices([["a", "b"], ["c"]], [["a", "b", "c"], []])
    np.testing.assert_allclose(jac, [[2 / 3, 0.0], [1 / 3, 0.0]])
    assert tr[0, 0] == pytest.approx(2 / (np.log1p(2) + np.log1p(3)))
    assert tr[1, 1] == 0.0


def test_simhash_is_order_free_and_detects_change() -> None:
    assert sc.simhash(["a", "b", "c"]) == sc.simhash(["c", "a", "b"])
    m = sc.simhash_matrix([["a", "b", "c"]], [["a", "b", "c"], ["x", "y", "z"]])
    assert m[0, 0] == 1.0 and m[0, 1] < 1.0


def test_features_are_aggregates_only() -> None:
    a = pd.DataFrame({"name": ["zebra-713", "okapi-29"], "v": [98765.4321, 1.5]})
    text = json.dumps(sc.pair_features(a, a))
    assert "zebra" not in text and "98765" not in text


def test_fit_predict_learns_a_separable_rule() -> None:
    rng = np.random.default_rng(0)
    x = rng.random((200, 14))
    y = x[:, 0] > 0.5
    p = sc.fit_predict(x[:150], y[:150], x[150:], seed=1)
    assert p.shape == (50,)
    assert np.mean((p >= 0.5) == y[150:]) > 0.9
    np.testing.assert_array_equal(p, sc.fit_predict(x[:150], y[:150], x[150:], seed=1))
