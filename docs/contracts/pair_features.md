# Contract: `datasetdna/features/pair_features.py` (v1.1)

Owner writes the file. Tests: `tests/unit/test_pair_features.py` and `tests/property/test_pair_features_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/pair_features.md`.

## 1. Purpose
Turn two table sketches and their two column alignments into one fixed, named row of numbers for the Phase 4 models.

Design choices (owner, D-040):
- **two blocks plus differences**: every directional feature appears as `ab_*` and `ba_*`, and key ones also as `diff_* = ab_* − ba_*`;
- **per-column summaries are weighted** by `log(1 + n_distinct)`;
- a feature that **can't be computed is `NaN`**.

Sketches and alignments only. Nothing from benchmark recipes, no raw values, no dates. Only the `names` group reads column names.

## 2. Direction words
- `ab` means "measured as if **a is the parent and b is the child**". Its alignment is `ab = match_columns(b, a)`: pairs have `child` in b and `parent` in a; `new` are b's columns; `dropped` are a's columns.
- `ba` is the same with the roles swapped: `ba = match_columns(a, b)`.
- In the formulas below, for direction `d`, **P** is the parent-side table, **C** the child-side table and **AL** the alignment (child = C).

## 3. Constants
| Name | Type | Meaning |
|---|---|---|
| `FEATURE_NAMES` | `tuple[str, ...]` | Every feature name, in the exact order of section 5. |
| `FEATURE_GROUPS` | `Mapping[str, str]` | Feature name → group, one of `"value"`, `"alignment"`, `"rows"`, `"shape"`, `"names"`. Has exactly the keys of `FEATURE_NAMES`. |
| `GROUPS` | `tuple[str, ...]` | `("value", "alignment", "rows", "shape", "names")`. |
| `VALUE_KINDS` | `frozenset[TransformKind]` | `{EXACT, ROUNDED, BINNED}`: kinds backed by shared values. |

## 4. Helpers (definitions; you may write them any way you like)
- **Weight** of a column: `w(col) = log1p(col.n_distinct)`. An all-null column has weight 0.
- **Weighted mean** of `x` over a set of columns with weights `w`: `Σ w·x / Σ w`. If the set is empty or `Σ w == 0`: `NaN`.
- **Weighted share** of a subset S of a set T: `Σ_{S} w / Σ_{T} w`. If `Σ_{T} w == 0`: `NaN`.
- **Containment of a pair**: `transforms.containment(child_col.exact, parent_col.exact)` (loop 6).
- **Plain min / max** over pairs: the minimum / maximum of the values; `NaN` when there are no pairs.
- Sums run over pairs in alignment order (sorted by child name) and over columns in name order, so the column order of the inputs never changes a result.

For pairs, the weight is the **child** column's weight, unless stated otherwise.

## 5. Features, in order

### 5.1 Directional block, for `d` in `("ab", "ba")` (all of `ab_*` first, then all of `ba_*`)
Inside each block, in this order:

| Name | Group | Definition |
|---|---|---|
| `{d}_containment_wmean` | value | Weighted mean of pair containment over AL's pairs. |
| `{d}_containment_min` | value | Plain min of pair containment over AL's pairs. |
| `{d}_containment_max` | value | Plain max of pair containment over AL's pairs. |
| `{d}_value_cover` | value | Weighted share, among **all** of C's columns, of child columns in a pair whose kind is in `VALUE_KINDS`. |
| `{d}_share_exact` | alignment | Weighted share, among all of C's columns, of child columns paired as `EXACT`. |
| `{d}_share_rounded` | alignment | Same for `ROUNDED`. |
| `{d}_share_binned` | alignment | Same for `BINNED`. |
| `{d}_share_recoded` | alignment | Same for `RECODED`. |
| `{d}_share_scaled` | alignment | Same for `SCALED`. |
| `{d}_share_new` | alignment | Weighted share, among all of C's columns, of columns in `AL.new`. |
| `{d}_share_dropped` | alignment | Weighted share, among all of P's columns (P's weights), of columns in `AL.dropped`. |
| `{d}_score_wmean` | alignment | Weighted mean of `pair.score` over AL's pairs. |
| `{d}_row_containment` | rows | See 5.4. |
| `{d}_row_ratio` | shape | `C.n_rows / P.n_rows`; `NaN` if `P.n_rows == 0`. |
| `{d}_col_ratio` | shape | `len(C.columns) / len(P.columns)`; `NaN` if P has no columns. |
| `{d}_distinct_ratio_wmean` | shape | Weighted mean over pairs of `c.n_distinct / p.n_distinct`; a pair with `p.n_distinct == 0` is left out. |
| `{d}_null_gap_wmean` | shape | Weighted mean over pairs of `c.null_rate − p.null_rate`. |
| `{d}_decimal_loss_wmean` | shape | Weighted mean, over pairs where both `decimals` are not `None`, of `p.decimals − c.decimals`. |
| `{d}_name_match` | names | Weighted share, among AL's pairs, of pairs whose `child == parent` name. |

The shares `share_exact … share_scaled` and `share_new` add up to 1 whenever C has positive total weight (every child column is either paired or new).

### 5.2 Differences (in this order)
`diff_X = ab_X − ba_X` for X in:
`containment_wmean`, `value_cover`, `share_new`, `share_dropped`, `row_containment`, `row_ratio`, `distinct_ratio_wmean`, `decimal_loss_wmean`.
Each `diff_*` belongs to the same group as `ab_X`. If either side is `NaN`, the difference is `NaN`.

### 5.3 Symmetric features (in this order)
| Name | Group | Definition |
|---|---|---|
| `log_rows_min` | shape | `log1p(min(a.n_rows, b.n_rows))` |
| `log_rows_max` | shape | `log1p(max(a.n_rows, b.n_rows))` |
| `n_cols_min` | shape | `min(len(a.columns), len(b.columns))` |
| `n_cols_max` | shape | `max(len(a.columns), len(b.columns))` |
| `name_jaccard` | names | `|names(a) ∩ names(b)| / |names(a) ∪ names(b)|`; `NaN` if both tables have no columns. |

### 5.4 Row containment
`{d}_row_containment` is `NaN` unless all of these hold:
- `C.rows` and `P.rows` are not `None`, and both have at least one row record;
- the column map `{pair.child: pair.parent for pair in AL.pairs if pair.child in C.rows.columns and pair.parent in P.rows.columns}` is not empty;
- at least one of C's row records **and** at least one of P's row records have `score ≤ t`, where `t = min(C.rows.threshold, P.rows.threshold)` (v1.1). Otherwise one side has no comparable row, and "no comparable rows" must not read as "no shared rows".

Then it is `estimate_row_containment(C.rows, P.rows, column_map, coarse=…)`, where `coarse` holds the child names of the mapped pairs whose kind is `ROUNDED`.

## 6. `pair_features(a: TableSketch, b: TableSketch, ab: Alignment, ba: Alignment) -> dict[str, float]`
Returns a dict whose keys are exactly `FEATURE_NAMES`, in that order. Every value is a Python `float`: finite or `NaN`, never `±inf`.

## 7. Errors
| Case | Raises |
|---|---|
| A name in `ab` (pair child or `new`) is not a column of `b`, or a name in `ab` (pair parent or `dropped`) is not a column of `a`; the same for `ba` with the roles swapped | `ValueError` |

## 8. Invariants (property-tested)
- Keys equal `FEATURE_NAMES` in order; every value is a finite float or `NaN`.
- **Swap:** `pair_features(b, a, ba, ab)` holds, for every `X`, `ab_X` = the original `ba_X` and `ba_X` = the original `ab_X`; every `diff_*` changes sign; symmetric features are unchanged (NaN stays NaN).
- **Column order:** shuffling the columns of `a` or `b` (and recomputing both alignments) changes no feature (up to 1e-9).
- **Names:** renaming every column (both tables, consistently with fresh names), and recomputing the alignments, changes only `names` features, as long as no two columns in one table have identical sketches.
- **Self pair:** `pair_features(t, t, m, m)` with `m = match_columns(t, t)`, for a table whose columns share no values with each other: `ab_containment_wmean = 1`, `ab_share_exact = 1`, `ab_share_new = 0`, `ab_share_dropped = 0`, `ab_row_ratio = 1`, `name_jaccard = 1`, every finite `diff_*` is 0.
- **Empty tables:** a table with no columns never raises. Its value, alignment and names features are `NaN` where 5.1 says so.
- Same inputs, same output. Inputs are never modified.

## 9. Changes
- v1.1 (2026-12-22, owner chose, loop 8 review round 1): row containment is `NaN` when either side has no row under the shared threshold, instead of `0.0`.

## 10. Known limits
- A child built only from low-cardinality columns has small weights everywhere; its shares rest on few, weak columns.
- Row containment is `NaN` for most wide tables at 32 KiB, because their row sketches keep no rows (Phase 2).
- Names are a feature group of their own. The Phase 4 ablation measures how much the model leans on them.
