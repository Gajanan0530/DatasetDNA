# Contract: `datasetdna/models/calibrate.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_calibrate.py` and `tests/property/test_calibrate_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/calibrate.md`.

## 1. Purpose
Turn raw yes/no chances into calibrated ones (Platt scaling), and measure calibration (ECE, Brier score, reliability bins).

Design choices (owner, D-043):
- **Platt scaling everywhere**;
- **ECE with 10 equal-width bins** (the bin count stays a parameter for experiments);
- **a symmetric option** for direction: no intercept, so `p(swap) = 1 − p` and 0.5 stay intact.

Not here: which chances to fit on (loop 12 uses out-of-fold chances), choosing the direction threshold (loop 12).

## 2. Constants
| Name | Value |
|---|---|
| `EPS` | `1e-6`: chances are clipped to `[EPS, 1 − EPS]` before `logit`. |
| `N_BINS` | `10`: the default number of ECE and reliability bins. |

Use `scipy.special.logit` and `scipy.special.expit` (the sigmoid); they are stable at the ends.

## 3. Input checks (shared)
Wherever a function takes `p` (chances) and `y` (true answers):
- `p` must be a 1-D array of finite values in [0, 1] (NaN or outside → `ValueError`);
- `y` must be 1-D, the same length as `p`, holding only 0/1 or `False`/`True` (anything else → `ValueError`);
- inputs are never modified.

## 4. `class PlattCalibrator`
### `__init__(self, symmetric: bool = False) -> None`
Stores the flag. Unfitted until `fit` is called.

### `fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator`
- `z = logit(clip(p, EPS, 1 − EPS))`.
- Fits `sklearn.linear_model.LogisticRegression(alpha=1e-4, max_iter=1000, fit_intercept=not symmetric)` on the single feature `z` (shape `(n, 1)`) with targets `y`.
- **When symmetric**, it fits on the mirrored data added as well: features `concatenate(z, −z)`, targets `concatenate(y, 1 − y)`. Without an intercept this leaves the best `a` unchanged in principle (the fit already treats both orders alike), but it guarantees both classes are present, which scikit-learn requires, and it makes the fit order-free. (`alpha` replaces the deprecated `C`; `alpha = 1e-4` is `C = 1e4`, a very light penalty that keeps `a` finite when the data are perfectly separable.)
- Stores `self.a_` (the coefficient) and `self.b_` (the intercept) as Python floats; `b_ == 0.0` exactly when `symmetric`.
- Returns `self`.
- Raises `ValueError` on bad input (section 3), when `n == 0`, and, **when not symmetric**, when `y` has only one class or `p` has fewer than 2 distinct values after clipping (a two-number fit isn't identifiable then). A symmetric fit accepts a single class: loop 12 fits direction on pairs where `a` is always the parent.

### `transform(self, p: np.ndarray) -> np.ndarray`
- Returns float64 `expit(a_ · logit(clip(p, EPS, 1 − EPS)) + b_)`, same shape as `p`.
- Raises `RuntimeError` if not fitted; `ValueError` if `p` fails section 3. An empty `p` gives an empty array.
- When symmetric: `transform(1 − p) = 1 − transform(p)` (up to 1e-12), and `transform` of exactly 0.5 is exactly 0.5 (because `logit(0.5)` is exactly 0).

## 5. Metrics
Bins are equal-width: bin `k` (0-based) of `n_bins` holds `p` with `min(floor(p · n_bins), n_bins − 1) == k`, so `p = 1.0` falls in the top bin. `n_bins` must be an integer ≥ 1, else `ValueError`. Empty `p` → `ValueError`.

### `expected_calibration_error(p, y, n_bins: int = N_BINS) -> float`
`Σ over non-empty bins of (count_k / n) · |frac_pos_k − mean_p_k|`, where `mean_p_k` is the bin's average chance and `frac_pos_k` its share of `y = 1`.

### `brier_score(p, y) -> float`
`mean((p − y)²)`.

### `@dataclass(frozen=True) class ReliabilityBin`
Fields: `lo: float`, `hi: float` (the bin's edges, `k / n_bins` and `(k + 1) / n_bins`), `count: int`, `mean_p: float`, `frac_pos: float`. For an empty bin, `count == 0` and `mean_p` and `frac_pos` are NaN.

### `reliability_bins(p, y, n_bins: int = N_BINS) -> list[ReliabilityBin]`
One entry per bin, in order, **including empty bins**. Counts sum to `n`, and ECE equals the weighted sum computed from these bins.

## 6. Invariants (tested)
- Platt recovers known `a` and `b` on large simulated data (within 0.15).
- Fitting on miscalibrated chances and transforming held-out ones lowers the ECE.
- Symmetric: `b_ == 0.0`, mirrored output, exactly 0.5 at 0.5, and fitting on `(p, y)` gives the same `a_` as fitting on `(1 − p, 1 − y)`.
- Output is non-decreasing in `p` when `a_ > 0`. Results are repeatable and survive `pickle`.
- ECE and Brier score are in [0, 1]; ECE matches the reliability bins.

## 7. Known limits
- Platt can only fix S-shaped miscalibration; other shapes stay partly uncorrected.
- ECE depends on the bin count; reports must state it (10).
- Rare labels give noisy ECE per fold; loop 12 reports the mean and spread over folds.
