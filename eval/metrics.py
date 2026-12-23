"""The scores for the Phase 5 evaluation: yes/no scores (precision, recall,
F1), direction accuracy and abstain rate, the mean and spread over
cross-validation folds, and a cluster bootstrap confidence interval for any
of them.

Contract: docs/contracts/metrics.md (v1.0).

Design choices (D-050):
1. The bootstrap redraws whole base datasets (a cluster bootstrap), with a
   percentile interval: the 360 test pairs come from only 24 bases, and
   pairs from one base share each other's mistakes, so redrawing single
   pairs would understate the real uncertainty.
2. An undefined score (0/0, such as recall with no true positives) is
   ``None``, never 0.0 and never NaN: it can't silently enter an average.
3. A bootstrap redraw with an undefined score is skipped, and the count of
   valid redraws is reported alongside the interval.

ECE, Brier and reliability bins live in ``models/calibrate.py`` (D-039);
AUC comes from scikit-learn. This module needs only NumPy and the standard
library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

DIRECTIONS: tuple[str, ...] = ("A_IS_PARENT", "B_IS_PARENT")
UNDETERMINED = "UNDETERMINED"
N_BOOT = 1000
LEVEL = 0.95


def _check_binary_1d(values: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape!r}")
    if arr.dtype == np.bool_:
        return arr
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold only 0/1 or True/False, got dtype {arr.dtype!r}")
    f = arr.astype(np.float64)
    if not np.all((f == 0.0) | (f == 1.0)):
        raise ValueError(f"{name} must hold only 0/1 or True/False")
    return f.astype(bool)


@dataclass(frozen=True)
class BinaryScores:
    n: int
    positives: int
    predicted: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    f1: float | None


def binary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> BinaryScores:
    y = _check_binary_1d(y_true, name="y_true")
    p = _check_binary_1d(y_pred, name="y_pred")
    if y.shape != p.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {y.shape!r} and {p.shape!r}"
        )

    n = y.shape[0]
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    tn = int(np.sum(~y & ~p))
    positives = int(np.sum(y))
    predicted = int(np.sum(p))

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1_denom = 2 * tp + fp + fn
    f1 = (2 * tp) / f1_denom if f1_denom > 0 else None

    return BinaryScores(
        n=n,
        positives=positives,
        predicted=predicted,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def per_label_scores(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]
) -> dict[str, BinaryScores]:
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.ndim != 2:
        raise ValueError(f"y_true must be 2-D, got shape {y.shape!r}")
    if p.shape != y.shape:
        raise ValueError(
            f"y_pred must have the same shape as y_true, got {p.shape!r} vs {y.shape!r}"
        )
    if y.shape[1] != len(labels):
        raise ValueError(f"y_true has {y.shape[1]} columns but {len(labels)} labels were given")
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must be distinct, got {list(labels)!r}")

    return {label: binary_scores(y[:, j], p[:, j]) for j, label in enumerate(labels)}


def macro_f1(scores: Mapping[str, BinaryScores]) -> float | None:
    values = [s.f1 for s in scores.values() if s.f1 is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


@dataclass(frozen=True)
class DirectionScores:
    n: int
    decided: int
    correct: int
    accuracy: float | None
    abstain_rate: float | None


def direction_scores(decisions: Sequence[str], truth: Sequence[str]) -> DirectionScores:
    decisions_list = list(decisions)
    truth_list = list(truth)
    if len(decisions_list) != len(truth_list):
        raise ValueError(
            f"decisions and truth must have the same length, "
            f"got {len(decisions_list)} and {len(truth_list)}"
        )
    allowed = {*DIRECTIONS, UNDETERMINED}
    for d in decisions_list:
        if d not in allowed:
            raise ValueError(f"unknown decision {d!r}")
    for t in truth_list:
        if t not in DIRECTIONS:
            raise ValueError(f"unknown truth value {t!r}")

    n = len(decisions_list)
    decided = sum(1 for d in decisions_list if d != UNDETERMINED)
    correct = sum(
        1 for d, t in zip(decisions_list, truth_list, strict=True) if d != UNDETERMINED and d == t
    )
    accuracy = correct / decided if decided > 0 else None
    abstain_rate = (n - decided) / n if n > 0 else None

    return DirectionScores(
        n=n,
        decided=decided,
        correct=correct,
        accuracy=accuracy,
        abstain_rate=abstain_rate,
    )


@dataclass(frozen=True)
class FoldSummary:
    mean: float | None
    std: float | None
    n_folds: int


def fold_summary(values: Sequence[float | None]) -> FoldSummary:
    valid: list[float] = []
    for v in values:
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"fold value must be finite or None, got {v!r}")
        valid.append(fv)

    n_folds = len(valid)
    if n_folds == 0:
        return FoldSummary(mean=None, std=None, n_folds=0)

    arr = np.array(valid, dtype=np.float64)
    return FoldSummary(mean=float(np.mean(arr)), std=float(np.std(arr)), n_folds=n_folds)


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float | None
    low: float | None
    high: float | None
    level: float
    n_boot: int
    n_valid: int


def _validated_score(score: float | None) -> float | None:
    if score is None:
        return None
    fscore = float(score)
    if not math.isfinite(fscore):
        raise ValueError(f"metric returned a non-finite score: {score!r}")
    return fscore


def group_bootstrap(
    metric: Callable[[np.ndarray], float | None],
    groups: Sequence[str],
    *,
    seed: int,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
) -> BootstrapCI:
    groups_list = list(groups)
    if not groups_list:
        raise ValueError("groups must not be empty")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError(f"n_boot must be an int >= 1, got {n_boot!r}")
    if isinstance(level, bool) or not isinstance(level, float) or not (0.0 < level < 1.0):
        raise ValueError(f"level must be a float strictly between 0 and 1, got {level!r}")

    n = len(groups_list)
    estimate = _validated_score(metric(np.arange(n, dtype=np.intp)))

    names = sorted({*groups_list})
    rows: dict[str, list[int]] = {g: [] for g in names}
    for i, g in enumerate(groups_list):
        rows[g].append(i)
    row_arrays = [np.array(rows[g], dtype=np.intp) for g in names]
    k = len(names)

    rng = np.random.default_rng(seed)
    valid: list[float] = []
    for _ in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([row_arrays[pick] for pick in picks])
        score = _validated_score(metric(idx))
        if score is not None:
            valid.append(score)

    n_valid = len(valid)
    if n_valid == 0:
        low: float | None = None
        high: float | None = None
    else:
        low = float(np.percentile(valid, 100 * (1 - level) / 2))
        high = float(np.percentile(valid, 100 * (1 + level) / 2))

    return BootstrapCI(
        estimate=estimate,
        low=low,
        high=high,
        level=level,
        n_boot=int(n_boot),
        n_valid=n_valid,
    )
