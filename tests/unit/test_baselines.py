"""Tests for eval/baselines/trivial.py."""

from __future__ import annotations

import numpy as np
import pytest

from tests.owner import import_owner_module
from tests.relation_helpers import COL, WIDTH

import_owner_module("datasetdna.features.pair_features")
from eval.baselines import trivial as tb  # noqa: E402  (needs the owner module above)


def _rows(n: int) -> np.ndarray:
    return np.zeros((n, WIDTH))


def test_name_score_reads_jaccard_and_fills_nan() -> None:
    x = _rows(2)
    x[0, COL["name_jaccard"]] = 0.4
    x[1, COL["name_jaccard"]] = np.nan
    np.testing.assert_array_equal(tb.name_score(x), [0.4, 0.0])


def test_shape_score() -> None:
    x = _rows(2)
    x[:, COL["n_cols_min"]] = [5, 4]
    x[:, COL["n_cols_max"]] = [10, 4]
    x[:, COL["log_rows_min"]] = [np.log1p(10), np.log1p(7)]
    x[:, COL["log_rows_max"]] = [np.log1p(10), np.log1p(7)]
    np.testing.assert_allclose(tb.shape_score(x), [0.5, 1.0])


def test_overlap_score_takes_max_and_handles_nan() -> None:
    x = _rows(3)
    x[:, COL["ab_containment_wmean"]] = [0.2, np.nan, np.nan]
    x[:, COL["ba_containment_wmean"]] = [0.7, 0.3, np.nan]
    np.testing.assert_allclose(tb.overlap_score(x), [0.7, 0.3, 0.0])


def test_best_cutoff_maximizes_f1() -> None:
    score = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    y = np.array([False, False, True, True, True])
    assert tb.best_cutoff(score, y) == 0.6
    with pytest.raises(ValueError):
        tb.best_cutoff(np.zeros(0), np.zeros(0, dtype=bool))


def test_related_oof_tunes_on_other_folds() -> None:
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.4])
    y = np.array([False, True, False, True, False, True])
    fold = np.array([0, 0, 1, 1, 2, 2])
    pred = tb.related_oof(score, y, fold)
    # Fold 2's cut-off comes from folds 0 and 1 (0.8), so 0.4 is predicted "no".
    assert pred.tolist() == [False, True, False, True, False, False]


def test_bigger_is_parent() -> None:
    x = _rows(4)
    x[:, COL["ab_row_ratio"]] = [0.5, 2.0, 1.0, 1.0]
    x[:, COL["ab_col_ratio"]] = [1.0, 1.0, 0.8, 1.0]
    assert tb.bigger_is_parent(x) == ["A_IS_PARENT", "B_IS_PARENT", "A_IS_PARENT", "UNDETERMINED"]
    s = tb.direction_summary(tb.bigger_is_parent(x))
    assert s == {"n": 4, "accuracy_on_decided": round(2 / 3, 4), "abstain_rate": 0.25}
