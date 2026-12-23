# Contract: `eval/metrics.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_metrics.py` and `tests/property/test_metrics_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/metrics.md`.

## 1. Purpose
The scores for the Phase 5 evaluation:
- yes/no scores (precision, recall, F1), per label and macro-averaged;
- direction accuracy and abstain rate;
- the mean and spread over folds;
- a cluster bootstrap confidence interval for any score.

Design choices (owner, D-050):
- **The bootstrap redraws whole bases**, with a percentile interval;
- **an undefined score is `None`**;
- **a redraw with an undefined score is skipped**, and the number of valid redraws is reported.

Not here: ECE, Brier and reliability bins (`models/calibrate.py`), AUC (scikit-learn), rounding (callers round when they write results).

Only NumPy and the standard library are needed.

## 2. Constants
| Name | Value |
|---|---|
| `DIRECTIONS` | `("A_IS_PARENT", "B_IS_PARENT")`: the allowed true directions. |
| `UNDETERMINED` | `"UNDETERMINED"`: the abstain decision. |
| `N_BOOT` | `1000`: the default number of bootstrap redraws. |
| `LEVEL` | `0.95`: the default interval level. |

## 3. Input checks (shared)
- Yes/no inputs (`y_true`, `y_pred`) are 1-D, or 2-D for per-label scores, and hold only 0/1 or `False`/`True`. Anything else, such as 2, 0.5 or NaN, raises `ValueError`. They are read as booleans.
- Paired inputs must have the same shape; otherwise `ValueError`.
- Inputs are never modified.

## 4. Yes/no scores
### `@dataclass(frozen=True) class BinaryScores`
Fields, in this order:
- `n: int`, `positives: int` (true yes), `predicted: int` (called yes);
- `tp: int`, `fp: int`, `fn: int`, `tn: int`;
- `precision: float | None`, `recall: float | None`, `f1: float | None`.

### `binary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> BinaryScores`
- 1-D inputs of equal length. Length 0 is allowed: all counts 0, all scores `None`.
- `precision = tp / (tp + fp)`, or `None` when `tp + fp == 0`.
- `recall = tp / (tp + fn)`, or `None` when `tp + fn == 0`.
- `f1 = 2·tp / (2·tp + fp + fn)`, or `None` when `2·tp + fp + fn == 0`. So F1 is 0.0, not `None`, when there are true yes pairs but none is found.
- Scores are Python `float`; counts are Python `int`.

### `per_label_scores(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> dict[str, BinaryScores]`
- `y_true` and `y_pred` are 2-D, shape `(n, L)` with `L == len(labels)`; otherwise `ValueError`. Labels must be distinct (`ValueError`).
- Returns `{label: binary_scores(y_true[:, j], y_pred[:, j])}`, in the order of `labels`.

### `macro_f1(scores: Mapping[str, BinaryScores]) -> float | None`
The plain mean of the F1 values that are not `None`. `None` if there are none (including an empty mapping).

## 5. Direction scores
### `@dataclass(frozen=True) class DirectionScores`
Fields, in this order: `n: int`, `decided: int`, `correct: int`, `accuracy: float | None`, `abstain_rate: float | None`.

### `direction_scores(decisions: Sequence[str], truth: Sequence[str]) -> DirectionScores`
- `decisions` holds values from `DIRECTIONS` or `UNDETERMINED`. `truth` holds values from `DIRECTIONS` only. Equal lengths. Anything else raises `ValueError`.
- `decided` counts the decisions other than `UNDETERMINED`. `correct` counts the decided pairs whose decision equals the truth.
- `accuracy = correct / decided`, or `None` when `decided == 0`.
- `abstain_rate = (n − decided) / n`, or `None` when `n == 0`.

## 6. Over folds
### `@dataclass(frozen=True) class FoldSummary`
Fields: `mean: float | None`, `std: float | None`, `n_folds: int`.

### `fold_summary(values: Sequence[float | None]) -> FoldSummary`
- `None` values are skipped (the loop 9 note); `n_folds` counts the rest.
- `mean` is the plain mean. `std` is the population standard deviation (`ddof = 0`, as `np.std`). Both are `None` when `n_folds == 0`. `std` is 0.0 for one value.
- A non-finite value (NaN, infinity) raises `ValueError`: undefined scores must be `None`.

## 7. Cluster bootstrap
### `@dataclass(frozen=True) class BootstrapCI`
Fields, in this order: `estimate: float | None`, `low: float | None`, `high: float | None`, `level: float`, `n_boot: int`, `n_valid: int`.

### `group_bootstrap(metric: Callable[[np.ndarray], float | None], groups: Sequence[str], *, seed: int, n_boot: int = N_BOOT, level: float = LEVEL) -> BootstrapCI`
`metric` takes an array of row indices (`np.intp`) and returns a score, or `None`. The caller's data stay in the caller: for example, `lambda idx: binary_scores(y[idx], p[idx]).f1`.

1. `groups[i]` is the group (base dataset) of row `i`. It must be non-empty (`ValueError`). `n_boot` must be an `int` ≥ 1 (`bool` is refused) and `level` a float strictly between 0 and 1; otherwise `ValueError`.
2. `estimate = metric(np.arange(n))`, on all rows in their order.
3. The distinct groups, in sorted order, are `G_0 … G_{k−1}`. The rows of each group keep their original order.
4. `rng = np.random.default_rng(seed)`, made once. For each of `n_boot` redraws:
   - `picks = rng.integers(0, k, size=k)`;
   - the redraw's indices are the rows of `G_picks[0]`, then the rows of `G_picks[1]`, and so on (a group picked twice appears twice);
   - `metric(indices)` is called.
5. A redraw whose score is `None` is skipped. `n_valid` counts the rest. A non-finite score raises `ValueError`.
6. `low` and `high` are `np.percentile(valid, 100·(1 − level)/2)` and `np.percentile(valid, 100·(1 + level)/2)`, using NumPy's default (linear) method, as Python floats. Both are `None` when `n_valid == 0`.
7. The same inputs and seed give the same result.

## 8. Examples (worked by hand; the tests use them)
- `y_true = [1, 1, 0, 0]`, `y_pred = [1, 0, 1, 0]`: tp 1, fp 1, fn 1, tn 1; precision 0.5, recall 0.5, F1 0.5.
- `y_true = [0, 0]`, `y_pred = [0, 0]`: precision, recall and F1 all `None`.
- `y_true = [1, 1]`, `y_pred = [0, 0]`: precision `None`, recall 0.0, F1 0.0.
- `direction_scores(["A_IS_PARENT", "UNDETERMINED", "B_IS_PARENT", "A_IS_PARENT"], ["A_IS_PARENT"] * 4)`: decided 3, correct 2, accuracy 2/3, abstain rate 0.25.
- `fold_summary([0.8, None, 0.6])`: mean 0.7, std 0.1, n_folds 2.
- `group_bootstrap` with every row in one group: every redraw holds all rows, so `low == high == estimate` for a metric that ignores row order.
