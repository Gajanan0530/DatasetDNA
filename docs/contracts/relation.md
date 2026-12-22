# Contract: `datasetdna/models/relation.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_relation.py` and `tests/property/test_relation_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/relation.md`.

## 1. Purpose
Learn, from loop 8 feature rows, the edge type of a pair (PARENT_OF, SIBLING, UNRELATED) and, for parent–child pairs, which of the 8 labels apply.

Design choices (owner, D-041):
- **one 3-class edge-type model, plus 8 yes/no label models trained on PARENT_OF pairs only**; "related" is `1 − P(UNRELATED)`;
- **both orientations, averaged**: training uses every row as given and swapped; prediction averages both, so the table order never matters;
- **no class weights**; loop 11 calibrates.

Not here: direction (loop 10), calibration (loop 11), cross-validation and saving (loop 12).

## 2. Constants
| Name | Value |
|---|---|
| `EDGE_TYPES` | `("PARENT_OF", "SIBLING", "UNRELATED")` — also the column order of `p_edge`. |
| `LABELS` | `("EXACT_COPY", "ROW_SUBSET", "COLUMN_SUBSET", "MERGE", "RECODE", "NUMERIC_TRANSFORM", "TARGET_CHANGE", "NOISE")` — also the column order of `p_labels`. |
| `XGB_PARAMS` | A `Mapping[str, object]` of XGBoost settings used for every model: `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `n_jobs=1`. The seed is not in it; it comes from the model. |

Name arrays in lower case (`features`, not `X`): the project's ruff rules (pep8-naming) reject capital variable names. Import XGBoost as `from xgboost.sklearn import XGBClassifier` (the top-level `xgboost` package doesn't declare its exports, so mypy strict rejects `from xgboost import XGBClassifier`).

## 3. `swap_features(features: np.ndarray) -> np.ndarray`
`features` has shape `(n, len(FEATURE_NAMES))`, columns in loop 8's `FEATURE_NAMES` order. Returns a **new** float array of the same shape where:
- every `ab_<x>` column holds the input's `ba_<x>` column, and every `ba_<x>` column holds the input's `ab_<x>` column;
- every `diff_<x>` column is negated (NaN stays NaN);
- every other column is unchanged.

So `swap_features(row(a, b)) == row(b, a)` for loop 8 rows, and `swap_features(swap_features(f)) == f`. The input is never modified.

Raises `ValueError` if `features` is not 2-D or its width is not `len(FEATURE_NAMES)`. `n = 0` is allowed.

## 4. `@dataclass(frozen=True) class RelationOutput`
| Field | Type | Meaning |
|---|---|---|
| `p_edge` | `np.ndarray`, shape `(n, 3)` | Probabilities in `EDGE_TYPES` order; each row sums to 1 (up to 1e-6). |
| `p_related` | `np.ndarray`, shape `(n,)` | Exactly `1 − p_edge[:, 2]`. |
| `p_labels` | `np.ndarray`, shape `(n, 8)` | P(label \| PARENT_OF), in `LABELS` order. |

All values are in [0, 1].

## 5. `class RelationModel`
### `__init__(self, seed: int = 0) -> None`
Stores the seed. Every XGBoost model gets `random_state=seed`.

### `fit(self, features: np.ndarray, edge: Sequence[str], labels: Sequence[Collection[str]]) -> RelationModel`
- `features`: shape `(n, len(FEATURE_NAMES))`, may hold NaN. `edge[i]` is in `EDGE_TYPES`. `labels[i]` is a subset of `LABELS`.
- **Edge model:** one multi-class `XGBClassifier` (`objective="multi:softprob"`), trained on `vstack(features, swap_features(features))` with the edge targets repeated (class `j` = `EDGE_TYPES[j]`).
- **Label models:** for each label, using only the PARENT_OF rows (in their input order) and their swapped copies:
  - if those rows hold both "has the label" and "doesn't", train a binary `XGBClassifier`;
  - otherwise (all yes, all no, or no PARENT_OF rows at all) store a **constant**: the share of PARENT_OF rows with the label, or 0.0 when there are none.
- Stores `self.feature_names = tuple(FEATURE_NAMES)`.
- Returns `self`. Never modifies `features`.

Raises `ValueError` when: `features` is not 2-D or has the wrong width; `n == 0`; `len(edge)` or `len(labels)` differs from `n`; an edge type or label is unknown; a non-PARENT_OF row has labels; any of the three edge types is missing from `edge`.

### `predict(self, features: np.ndarray) -> RelationOutput`
- Raises `RuntimeError` if the model is not fitted, `ValueError` for a wrong shape.
- `p_edge = (P_edge(f) + P_edge(swap_features(f))) / 2`, with `f = features`; the same averaging for each fitted label model. A constant label gives its constant on every row.
- `n = 0` gives empty arrays of the right shapes.

## 6. Invariants (tested)
- **Order-free:** `predict(f)` and `predict(swap_features(f))` are exactly equal.
- **Label models see only parent–child pairs:** adding SIBLING and UNRELATED rows to the training data leaves `p_labels` unchanged (same PARENT_OF rows, same order).
- **Learns:** on cleanly separable synthetic data, training accuracy of the edge model is high.
- **Repeatable:** the same seed and data give identical predictions. A fitted model survives `pickle` with identical predictions.
- Shapes, ranges, `p_related` and row sums as in section 4.

## 7. Known limits
- Label models answer "if parent–child, which changes"; their output means little for pairs that are not PARENT_OF.
- Grandparent and merge pairs are PARENT_OF in the benchmark, so the edge model doesn't separate a parent from a grandparent.
- Hyperparameters are fixed; loop 12 may revisit them inside cross-validation only.
