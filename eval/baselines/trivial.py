"""Trivial baselines for Phase 4 (spec: column-name match, shape match, value overlap).

Each "related" baseline turns a feature row into one score. The cut-off is chosen on
the training folds only (the score that gives the best F1 there) and applied to the
held-out fold, with the same grouped folds as `models/train.py`. So a baseline gets
exactly the same chances to tune as the learned model, and no more.

The direction baseline says "the bigger table is the parent": more rows wins, then
more columns; a tie is left undetermined.

Inputs are loop 8 feature rows (`FEATURE_NAMES` order) in recipe orientation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from datasetdna.features.pair_features import FEATURE_NAMES

_COL = {name: i for i, name in enumerate(FEATURE_NAMES)}
Score = Callable[[np.ndarray], np.ndarray]


def name_score(x: np.ndarray) -> np.ndarray:
    """Column-name match: Jaccard overlap of the two tables' column names."""
    return np.asarray(np.nan_to_num(x[:, _COL["name_jaccard"]], nan=0.0), dtype=np.float64)


def shape_score(x: np.ndarray) -> np.ndarray:
    """Shape match: column-count ratio times the row-count ratio (both in (0, 1])."""
    cols = x[:, _COL["n_cols_min"]] / np.maximum(x[:, _COL["n_cols_max"]], 1.0)
    rows = np.exp(x[:, _COL["log_rows_min"]] - x[:, _COL["log_rows_max"]])
    return np.asarray(np.nan_to_num(cols * rows, nan=0.0), dtype=np.float64)


def overlap_score(x: np.ndarray) -> np.ndarray:
    """Value overlap: the larger of the two weighted column containments."""
    both = np.stack([x[:, _COL["ab_containment_wmean"]], x[:, _COL["ba_containment_wmean"]]])
    out = np.full(x.shape[0], 0.0)
    has = ~np.all(np.isnan(both), axis=0)
    out[has] = np.nanmax(both[:, has], axis=0)
    return out


RELATED_BASELINES: dict[str, Score] = {
    "column_name_match": name_score,
    "shape_match": shape_score,
    "value_overlap": overlap_score,
}


def best_cutoff(score: np.ndarray, y: np.ndarray) -> float:
    """The cut-off ``c`` (predict related when ``score >= c``) with the best F1.

    Candidates are the distinct scores; ties in F1 go to the higher cut-off.
    """
    if score.size == 0:
        raise ValueError("no scores")
    best_c, best_f1 = float(np.max(score)) + 1.0, -1.0
    n_pos = int(y.sum())
    for c in np.unique(score):
        pred = score >= c
        tp = int((pred & y).sum())
        denom = int(pred.sum()) + n_pos
        f1 = 2 * tp / denom if denom else 0.0
        if f1 >= best_f1:
            best_c, best_f1 = float(c), f1
    return best_c


def related_oof(score: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Held-out yes/no predictions: each fold uses the cut-off tuned on the other folds."""
    pred = np.zeros(score.shape[0], dtype=bool)
    for k in np.unique(fold):
        test = fold == k
        c = best_cutoff(score[~test], y[~test])
        pred[test] = score[test] >= c
    return pred


def bigger_is_parent(x: np.ndarray) -> list[str]:
    """Direction by size: more rows, then more columns; otherwise undetermined."""
    out: list[str] = []
    for r, c in zip(x[:, _COL["ab_row_ratio"]], x[:, _COL["ab_col_ratio"]], strict=True):
        # ab_*_ratio = size of b / size of a: below 1 means a is bigger.
        if np.isfinite(r) and r != 1.0:
            out.append("A_IS_PARENT" if r < 1.0 else "B_IS_PARENT")
        elif np.isfinite(c) and c != 1.0:
            out.append("A_IS_PARENT" if c < 1.0 else "B_IS_PARENT")
        else:
            out.append("UNDETERMINED")
    return out


def direction_summary(decisions: Sequence[str]) -> dict[str, float | int | None]:
    """Accuracy on decided pairs and abstain rate, when ``a`` is always the true parent."""
    n = len(decisions)
    decided = [d for d in decisions if d != "UNDETERMINED"]
    right = sum(d == "A_IS_PARENT" for d in decided)
    return {
        "n": n,
        "accuracy_on_decided": round(right / len(decided), 4) if decided else None,
        "abstain_rate": round(1 - len(decided) / n, 4) if n else None,
    }
