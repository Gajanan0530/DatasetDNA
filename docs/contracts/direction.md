# Contract: `datasetdna/models/direction.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_direction.py` and `tests/property/test_direction_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/direction.md`.

## 1. Purpose
For a pair of tables, give the chance that table `a` is the parent, and turn a chance into a decision with an abstain option ("undetermined", as the spec allows).

Design choices (owner, D-042):
- **train both ways, average both ways:** the swap flips the answer by construction;
- **all PARENT_OF pairs** train the model (the caller decides which rows to pass; loop 12 passes parent_child, grandparent and merge);
- **`decide(p, threshold)`** with the threshold passed in; loop 12 picks it on calibrated chances.

Not here: related or not (loop 9), calibration (loop 11), choosing the threshold, cross-validation and saving (loop 12).

## 2. Reuse from loop 9
Import, don't copy: `XGB_PARAMS` and `swap_features` from `datasetdna.models.relation`. Import XGBoost as `from xgboost.sklearn import XGBClassifier`. Name arrays in lower case.

## 3. Constants
| Name | Value |
|---|---|
| `DIRECTIONS` | `("A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED")` |

## 4. `class DirectionModel`
### `__init__(self, seed: int = 0) -> None`
Stores the seed. The XGBoost model gets `**XGB_PARAMS`, `random_state=seed` and `objective="binary:logistic"`.

### `fit(self, features: np.ndarray, a_is_parent: Sequence[bool]) -> DirectionModel`
- `features`: shape `(n, len(FEATURE_NAMES))`, may hold NaN. `a_is_parent[i]` says whether row `i`'s table `a` is the parent.
- Trains one binary `XGBClassifier` `q` on `vstack(features, swap_features(features))` with targets `a_is_parent` followed by their opposites (`not a_is_parent[i]`). So both classes are always present, even when every `a_is_parent` is `True`, as in the benchmark.
- Stores `self.feature_names = tuple(FEATURE_NAMES)`. Returns `self`. Never modifies `features`.
- Raises `ValueError` when `features` is not 2-D or has the wrong width, when `n == 0`, or when `len(a_is_parent) != n`.

### `predict(self, features: np.ndarray) -> np.ndarray`
- Returns a float64 array of shape `(n,)`: the chance that `a` is the parent, computed exactly as

  `p = 0.5 + (q(f) − q(swap_features(f))) / 2`

  where `q(·)` is the model's probability of class 1 (`a` is parent), as float64.
- This form gives: `p(swap(f)) = 1 − p(f)` (up to 1e-12), and **exactly** 0.5 for a row that the swap leaves unchanged (identical tables), because `q(f) − q(f)` is exactly 0.
- `n = 0` gives an empty array. Raises `RuntimeError` if not fitted, `ValueError` for a wrong shape.

## 5. `decide(p: np.ndarray, threshold: float) -> list[str]`
For each chance `p_i`:
- `A_IS_PARENT` if `p_i > 0.5` and `p_i >= threshold`;
- `B_IS_PARENT` if `p_i < 0.5` and `p_i <= 1 − threshold`;
- `UNDETERMINED` otherwise. So `p_i == 0.5` is always undetermined, even with `threshold = 0.5`.

Raises `ValueError` when `threshold` is outside [0.5, 1], when `p` is not 1-D, or when any `p_i` is NaN or outside [0, 1]. An empty `p` gives `[]`. Never modifies `p`.

## 6. Invariants (tested)
- **Swap flips the answer:** `predict(swap_features(f)) == 1 − predict(f)` within 1e-12.
- **Identical tables:** a row equal to its own swap (for example `pair_features(a, a, …)`) gives exactly 0.5, and `decide` calls it undetermined.
- **Learns:** on separable synthetic parent-first rows, `p > 0.5` for at least 95%, and `p < 0.5` on their swaps.
- **Uses the targets:** training with every `a_is_parent = False` makes the same rows score below 0.5.
- **Trains with all `True`:** works (this needs the swapped copies; without them there is only one class).
- **Repeatable:** same seed and data give identical predictions; another seed gives different ones; a pickled model predicts the same.
- **Decide:** raising the threshold never decides more pairs; mirrored chances (`1 − p`) give mirrored decisions.

## 7. Known limits
- No date features: on real hubs the upload date is a strong hint, but benchmark tables have none (D-039).
- A grandparent pair counts as "a is parent"; the model says "ancestor", not "direct parent".
- The threshold is meaningful only on calibrated chances (loop 11).
