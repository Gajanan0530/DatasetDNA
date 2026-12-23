# Contract: `datasetdna/models/train.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_train.py` and `tests/property/test_train_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/train.md`.

## 1. Purpose
Cross-validate the relation and direction models by base dataset, calibrate their out-of-fold chances, pick the direction threshold, train and save the final bundle, and load and score with it.

Design choices (owner, D-044):
- **cross-fitted calibration** of out-of-fold chances;
- **threshold = the highest candidate whose abstain rate is ≤ 0.20**;
- **one pickle file plus a JSON sidecar**, checked before unpickling.

Builds on loops 9–11: `RelationModel`, `LABELS`, `EDGE_TYPES`, `swap_features` (relation); `DirectionModel`, `decide` (direction); `PlattCalibrator` (calibrate). Import, don't copy.

**Orientation:** every input row is in recipe orientation: for a PARENT_OF row, table `a` is the parent.

## 2. Constants
| Name | Value |
|---|---|
| `N_FOLDS` | `5` |
| `MAX_ABSTAIN` | `0.20` (D-038) |
| `THRESHOLDS` | `tuple(round(0.5 + 0.01 * i, 2) for i in range(51))`: 0.50, 0.51, … 1.00 |
| `BUNDLE_VERSION` | `1` |

## 3. `@dataclass(frozen=True) class OOFPredictions`
| Field | Shape | Meaning |
|---|---|---|
| `fold` | `(n,)` int | The fold (0 … `n_folds − 1`) that held the row out. |
| `p_edge` | `(n, 3)` | Raw out-of-fold edge chances. |
| `p_related` | `(n,)` | Raw out-of-fold "related" chance. |
| `p_labels` | `(n, 8)` | Raw out-of-fold label chances. |
| `p_direction` | `(n,)` | Raw out-of-fold chance that `a` is the parent, for PARENT_OF rows; NaN on other rows. |
| `cal_related` | `(n,)` | Cross-fitted calibrated `p_related`. |
| `cal_labels` | `(n, 8)` | Cross-fitted calibrated `p_labels` (raw where a calibrator can't be fitted, see 4.3). |
| `cal_direction` | `(n,)` | Cross-fitted calibrated `p_direction`; NaN on non-PARENT_OF rows. |

## 4. `cross_validate(features, edge, labels, groups, *, seed: int = 0, n_folds: int = N_FOLDS) -> OOFPredictions`
`features`, `edge`, `labels` as in `RelationModel.fit`; `groups[i]` is row `i`'s base dataset id (a string).

### 4.1 Folds
`GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(features, groups=groups)`; the `k`-th split's test rows get `fold == k`.

Raises `ValueError` when `len(groups) != n`, when `n_folds < 2`, or when there are fewer distinct groups than `n_folds`. Shape and label errors come from `RelationModel` and are not caught.

### 4.2 Raw out-of-fold chances
For each fold `k` (train = rows with `fold != k`, test = rows with `fold == k`):
- `RelationModel(seed=seed).fit(train rows)`, then `predict(test rows)` fills `p_edge`, `p_related`, `p_labels`;
- `DirectionModel(seed=seed).fit(train PARENT_OF rows, a_is_parent=[True, …])`, then `predict(test PARENT_OF rows)` fills `p_direction`.

### 4.3 Cross-fitted calibration
After all raw chances exist, for each fold `k`, with "others" = rows with `fold != k`:
- **related:** `PlattCalibrator().fit(p_related[others], y_related[others])`, where `y_related = (edge != "UNRELATED")`; transform fold `k`'s `p_related`.
- **each label `j`:** fit `PlattCalibrator()` on the PARENT_OF rows among the others, with `p_labels[:, j]` and `y = (LABELS[j] in labels[i])`, and transform `p_labels[:, j]` for **all** fold-`k` rows. If the fit raises `ValueError` (a single class, or a single distinct chance, as when the label model was a constant), fold `k` keeps the raw chances for that label.
- **direction:** `PlattCalibrator(symmetric=True).fit(p_direction[PARENT_OF others], all ones)`; transform fold `k`'s PARENT_OF rows.

Same inputs and seed always give identical results.

## 5. `choose_threshold(p_direction: np.ndarray, max_abstain: float = MAX_ABSTAIN) -> float`
`p_direction`: 1-D calibrated chances for PARENT_OF rows (in recipe orientation). Abstain rate at `t` = share of `decide(p_direction, t)` equal to `"UNDETERMINED"`.

Returns the **highest** `t` in `THRESHOLDS` with abstain rate ≤ `max_abstain`. If none qualifies (for example, too many chances of exactly 0.5), returns `0.5`, the lowest abstain rate possible.

Raises `ValueError` for an empty or non-1-D `p_direction`, NaN or values outside [0, 1], or `max_abstain` outside [0, 1].

## 6. `@dataclass(frozen=True) class Bundle`
Fields: `relation: RelationModel`, `direction: DirectionModel`, `cal_related: PlattCalibrator`, `cal_labels: tuple[PlattCalibrator | None, ...]` (8, in `LABELS` order), `cal_direction: PlattCalibrator`, `threshold: float`, `feature_names: tuple[str, ...]`, `seed: int`, `code_sha: str`.

## 7. `train_final(features, edge, labels, groups, *, code_sha: str, seed: int = 0, n_folds: int = N_FOLDS) -> tuple[Bundle, OOFPredictions]`
1. `oof = cross_validate(...)` with the same arguments.
2. Final calibrators, fitted on **all** raw out-of-fold chances, with the same rules as 4.3: `cal_related`; `cal_labels[j]` (or `None` when the fit raises `ValueError`); `cal_direction` (symmetric).
3. `threshold = choose_threshold(oof.cal_direction[PARENT_OF rows])`: the cross-fitted calibrated chances.
4. `relation = RelationModel(seed=seed).fit(all rows)`; `direction = DirectionModel(seed=seed).fit(all PARENT_OF rows, all True)`.
5. Returns the bundle (with `feature_names = tuple(FEATURE_NAMES)`) and `oof`.

## 8. `@dataclass(frozen=True) class Prediction` and `predict(bundle: Bundle, features: np.ndarray) -> Prediction`
| Field | Meaning |
|---|---|
| `p_edge` | `(n, 3)` raw edge chances. |
| `p_related` | `(n,)` `cal_related.transform(raw p_related)`. |
| `p_labels` | `(n, 8)` each column through its calibrator, or raw where it is `None`. |
| `p_direction` | `(n,)` `cal_direction.transform(direction.predict(features))`. |
| `direction` | `decide(p_direction, threshold)`. |

Raises `ValueError` if `bundle.feature_names` differs from today's `FEATURE_NAMES` (shape errors come from the models).

## 9. `save(bundle: Bundle, path: Path) -> None` and `load(path: Path) -> Bundle`
- `save` writes the pickled bundle to `path` and a sidecar to `path` plus `".json"` (for `models/bundle.pkl`, `models/bundle.pkl.json`), with keys: `bundle_version` (1), `feature_names` (list), `seed`, `code_sha`, `threshold`, and `versions` (a dict with `python`, `numpy`, `xgboost`, `sklearn`). The parent folder must exist.
- `load` reads the sidecar **first**: missing → `FileNotFoundError`; `bundle_version != 1` or `feature_names != list(FEATURE_NAMES)` → `ValueError`, **without unpickling**. Then it unpickles; an object that isn't a `Bundle`, or whose `feature_names` differ from the sidecar's, → `ValueError`.
- Pickle runs code when loading: only load bundles this project made. Say so in the docstring.

## 10. Invariants (tested)
- No group in two folds; fold indices match `GroupKFold` with the seed.
- Fold 0's raw chances equal a manual fit on folds 1–4 (no leakage, seeds passed on).
- Fold 0's calibrated chances equal calibrators fitted by hand on the other folds' raw chances.
- `predict` is order-free for `p_related`, flips `p_direction` under the swap (1e-12) and mirrors the decisions.
- `save` then `load` gives identical predictions; a mismatched sidecar is refused before unpickling.

## 11. Known limits
- The threshold is chosen on the same OOF chances the report then uses for direction accuracy, so that accuracy is slightly optimistic; the report says so.
- Hyperparameters are fixed (loop 9's `XGB_PARAMS`); no tuning here.
- Pickle bundles are for this project only, not for sharing.
