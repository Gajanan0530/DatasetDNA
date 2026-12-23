"""Turn raw yes/no chances into calibrated ones (Platt scaling), and measure
how well calibrated a set of chances is (ECE, Brier score, reliability bins).

Contract: docs/contracts/calibrate.md (v1.0).

Design choices (D-043):
1. Platt scaling everywhere: two numbers (``a_``, ``b_``) per output, stable
   even for the rarest labels, where isotonic regression would just
   memorize noise.
2. ECE with 10 equal-width bins (kept as a parameter, so experiments can
   vary it); a chance of exactly 1.0 falls in the top bin, not an eleventh.
3. A symmetric option for direction: fitting ``sigmoid(a * logit(p))`` with
   no intercept keeps ``logit(1 - p) = -logit(p)``, so the calibrated chance
   still flips under the swap and a chance of exactly 0.5 (``logit`` exactly
   0) stays exactly 0.5. The fit also adds the mirrored copies
   ``(1 - p, 1 - y)`` so scikit-learn always sees both classes, even though
   direction data can be all "a is parent"; without an intercept, the
   mirrored copies don't move the best-fit slope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
N_BINS = 10


def _check_p(p: np.ndarray, *, allow_empty: bool) -> np.ndarray:
    arr = np.asarray(p)
    if arr.ndim != 1:
        raise ValueError(f"p must be 1-D, got shape {arr.shape!r}")
    if arr.size == 0:
        if allow_empty:
            return arr.astype(np.float64)
        raise ValueError("p must not be empty")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("p must hold only finite values")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("p must hold only values in [0, 1]")
    return arr


def _check_y(y: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"y must be 1-D with length {n}, got shape {arr.shape!r}")
    if arr.dtype == np.bool_:
        return arr.astype(np.intp)
    f = arr.astype(np.float64)
    if not np.all((f == 0.0) | (f == 1.0)):
        raise ValueError("y must hold only 0/1 or True/False")
    return f.astype(np.intp)


def _check_metric_input(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_arr = _check_p(p, allow_empty=False)
    y_arr = _check_y(y, p_arr.shape[0])
    return p_arr, y_arr


def _check_n_bins(n_bins: int) -> None:
    is_int = isinstance(n_bins, (int, np.integer)) and not isinstance(n_bins, bool)
    if not is_int or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")


class PlattCalibrator:
    def __init__(self, symmetric: bool = False) -> None:
        self.symmetric = symmetric
        self.a_: float | None = None
        self.b_: float | None = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        p_arr = _check_p(p, allow_empty=False)
        y_arr = _check_y(y, p_arr.shape[0])

        clipped = np.clip(p_arr, EPS, 1.0 - EPS)
        z = logit(clipped)

        if self.symmetric:
            features = np.concatenate([z, -z]).reshape(-1, 1)
            targets = np.concatenate([y_arr, 1 - y_arr])
            fit_intercept = False
        else:
            if np.unique(y_arr).size < 2:
                raise ValueError("y must hold both classes for a non-symmetric fit")
            if np.unique(clipped).size < 2:
                raise ValueError("p must hold at least 2 distinct values after clipping")
            features = z.reshape(-1, 1)
            targets = y_arr
            fit_intercept = True

        model = LogisticRegression(alpha=1e-4, max_iter=1000, fit_intercept=fit_intercept)
        model.fit(features, targets)

        self.a_ = float(model.coef_[0][0])
        self.b_ = float(model.intercept_[0]) if fit_intercept else 0.0
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        if self.a_ is None or self.b_ is None:
            raise RuntimeError("PlattCalibrator is not fitted")
        p_arr = _check_p(p, allow_empty=True)
        if p_arr.size == 0:
            return p_arr
        clipped = np.clip(p_arr, EPS, 1.0 - EPS)
        out: np.ndarray = expit(self.a_ * logit(clipped) + self.b_)
        return out.astype(np.float64)


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_p: float
    frac_pos: float


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> list[ReliabilityBin]:
    _check_n_bins(n_bins)
    p_arr, y_arr = _check_metric_input(p, y)

    idx = np.minimum(np.floor(p_arr * n_bins).astype(np.intp), n_bins - 1)
    bins: list[ReliabilityBin] = []
    for k in range(n_bins):
        mask = idx == k
        count = int(mask.sum())
        lo = k / n_bins
        hi = (k + 1) / n_bins
        if count:
            mean_p = float(p_arr[mask].mean())
            frac_pos = float(y_arr[mask].mean())
        else:
            mean_p = float("nan")
            frac_pos = float("nan")
        bins.append(ReliabilityBin(lo=lo, hi=hi, count=count, mean_p=mean_p, frac_pos=frac_pos))
    return bins


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> float:
    bins = reliability_bins(p, y, n_bins=n_bins)
    n = sum(b.count for b in bins)
    total = sum((b.count / n) * abs(b.frac_pos - b.mean_p) for b in bins if b.count)
    return float(total)


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    p_arr, y_arr = _check_metric_input(p, y)
    return float(np.mean((p_arr - y_arr) ** 2))
