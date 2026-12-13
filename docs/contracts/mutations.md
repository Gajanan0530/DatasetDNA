# Contract: `benchmark/mutations.py` (OWNER)

Status: v1.3 (Phase 1).
- v1.3 (2026-12-13, owner chose option a): `round_numeric` widens small integer types to int64/Int64 when rounded values no longer fit.
- v1.1 (2026-12-13): `recode_categories` must produce new names; the v1 wording was ambiguous.
- v1.2 (2026-12-13, owner agreed): `change_target` relabel must produce new names; `bin_numeric` refuses a constant column; every value mutation refuses a column with no non-missing values. Also clarified: categorical mutations accept integer columns, and decimal rounding gives clean decimals. Tests: `tests/unit/test_mutations.py`, `tests/property/test_mutations_props.py`.
The owner may propose changes to this contract. The tests change with it, and are never weakened only to pass.

## Purpose
A library of small, seeded table changes ("mutations"). Each one takes a parent table and returns a child table, plus exact ground truth:
- what changed (taxonomy labels),
- the parameters,
- where every child row and child column came from.

The benchmark generator chains these to build labelled parent/child pairs.

## Public API

Everything below is importable from `benchmark.mutations`.

### Types

```text
class Label(StrEnum):
    EXACT_COPY, ROW_SUBSET, COLUMN_SUBSET, MERGE, RECODE, NUMERIC_TRANSFORM, TARGET_CHANGE, NOISE
    # each member's value equals its name, e.g. Label.ROW_SUBSET == "ROW_SUBSET"

@dataclass(frozen=True)
class Transform:
    kind: str                     # see "Transform kinds" below
    params: Mapping[str, Any]     # ground truth for this column; may hold value mappings (in memory only)

@dataclass(frozen=True)
class ColumnLineage:
    source: str | None            # parent column this child column came from; None if newly created
    transforms: tuple[Transform, ...]   # oldest first; () means unchanged

@dataclass(frozen=True)
class Step:
    name: str                     # the mutation function's name, e.g. "sample_rows"
    params: Mapping[str, Any]     # the keyword arguments used (JSON-serializable, no cell values)

@dataclass(frozen=True)
class MutationResult:
    child: pd.DataFrame
    labels: frozenset[Label]
    steps: tuple[Step, ...]
    row_map: np.ndarray           # int64, len == len(child): parent row position (iloc) of each child row
    row_parent: np.ndarray        # int64, len == len(child): which parent (0 unless MERGE)
    col_map: Mapping[str, ColumnLineage]   # keys == child columns, exactly
```

### Unary mutations
Signature: `f(df: pd.DataFrame, rng: np.random.Generator, *, ...) -> MutationResult`.

| Function | Keyword params | Label | What it does |
|---|---|---|---|
| `shuffle` | none | EXACT_COPY | Permutes the order of rows and of columns. |
| `sample_rows` | `frac: float` in (0, 1) | ROW_SUBSET | Keeps `max(1, floor(frac * n))` rows chosen without replacement, in their original relative order. |
| `filter_rows` | `column: str`, `keep_frac: float` in (0, 1) | ROW_SUBSET | **Numeric column:** threshold = `quantile(keep_frac, method "lower")` of the non-missing values; keeps rows with value <= threshold. **Categorical column:** keeps rows whose value is in a random subset of `max(1, floor(keep_frac * k))` of the k categories. Rows with a missing value in `column` are dropped. |
| `drop_columns` | `columns: Sequence[str]` | COLUMN_SUBSET | Removes the listed columns. |
| `add_id_column` | `name: str = "row_id"` | EXACT_COPY | Appends a column of unique int64 ids drawn by `rng`. ID columns are dropped by the canonicalizer, so this alone is still an exact copy. |
| `round_numeric` | `column: str`, `step: float` > 0 | NUMERIC_TRANSFORM | Rounds to the nearest multiple of `step`, half away from zero. When `step` has d decimal places (for example 0.1 has d = 1), every result is a clean d-decimal number: rounding 0.3 to step 0.1 gives exactly `0.3`, not `0.30000000000000004`. |
| `scale_numeric` | `column: str`, `factor: float` != 0, `offset: float = 0.0` | NUMERIC_TRANSFORM | `x * factor + offset` (unit change). |
| `standardize` | `column: str` | NUMERIC_TRANSFORM | `(x - mean) / std`, population std (ddof = 0), missing values ignored. |
| `bin_numeric` | `column: str`, `n_bins: int` >= 2, `strategy: "uniform" \| "quantile"` | NUMERIC_TRANSFORM | Replaces values with bin codes 0..n_bins-1. Refuses a constant column. |
| `recode_categories` | `column: str` | RECODE | Renames each category through a random one-to-one mapping **to new names that do not occur in the parent column** (for example `cat_0` … `cat_{k-1}`, assigned in random order). A permutation of the existing names is not allowed: it can leave categories unchanged and would make the RECODE label false. |
| `integer_encode` | `column: str`, `order: "sorted" \| "random"` | RECODE | Categories become integer codes 0..k-1. |
| `one_hot` | `column: str` | RECODE | Replaces `column` with k 0/1 columns named `f"{column}__{j}"` for j in 0..k-1, appended at the end. |
| `change_target` | `target: str`, `mode: "relabel" \| "binarize" \| "merge"` | TARGET_CHANGE | **relabel:** one-to-one rename of the classes **to new names that are not existing class names**, for example `class_0` … `class_{k-1}` in random order. A shuffle of the existing names is not allowed, because it can leave the target unchanged. **binarize:** one class chosen by `rng` becomes 1, all others 0. **merge:** two classes chosen by `rng` become one (the second takes the first's value). |
| `add_gaussian_noise` | `column: str`, `rel_scale: float` > 0 | NOISE | Adds `Normal(0, rel_scale * std)` noise to each non-missing value (std with ddof = 0). |

### Other functions
- **`split_rows(df, rng, *, test_frac: float) -> tuple[MutationResult, MutationResult]`**
  - Returns `(train, test)`, both labelled ROW_SUBSET.
  - Each row of `df` lands in exactly one of the two.
  - `test` gets `max(1, floor(test_frac * n))` rows, and `train` gets the rest. Both must be non-empty.
- **`concat_rows(parents: Sequence[pd.DataFrame], rng, *, shuffle: bool = True) -> MutationResult`**
  - Labelled MERGE.
  - Needs at least 2 parents with the same set of column names. Column order follows the first parent.
  - `row_parent[i]` is the parent's index in `parents`, and `row_map[i]` is the row's position inside that parent.
  - Every row of every parent appears exactly once.
- **`compose(df, rng, steps: Sequence[tuple[Callable[..., MutationResult], Mapping[str, Any]]]) -> MutationResult`**
  - Applies the unary mutations in order, passing the same `rng` along.
  - Results:
    - **`labels`:** the union of all step labels. EXACT_COPY is removed if any other label is present.
    - **`steps`:** all the steps, concatenated.
    - **`row_map`:** each child row's position in the *original* `df`, found by chaining the maps.
    - **`col_map`:** each child column's lineage back to the original `df`. `source` is the original column name (`None` if the column was created along the way), and `transforms` are concatenated oldest first.
  - An empty `steps` list raises `ValueError`.

## Transform kinds (`Transform.kind`)
| Kind | Used by |
|---|---|
| `round` | `round_numeric` |
| `scale` | `scale_numeric` |
| `standardize` | `standardize` |
| `bin` | `bin_numeric` |
| `recode` | `recode_categories` |
| `integer_encode` | `integer_encode` |
| `one_hot` | `one_hot` |
| `target_change` | `change_target` |
| `noise` | `add_gaussian_noise` |
| `new` | `add_id_column`, for the id column |

A column that a step does not touch keeps its lineage unchanged: `source` is the same name, and no transform is added.

## Invariants (every function)
1. **Input untouched.** The input DataFrame(s) are never modified.
2. **Deterministic.** The same input, the same seed for `rng` and the same params always give an identical `MutationResult`.
3. **Child shape.** The child has a fresh `RangeIndex` (0..n-1) and at least one row and one column.
4. **Row maps.** `row_map` and `row_parent` are int64 arrays with one entry per child row.
   - For every function except `concat_rows`, all `row_parent` values are 0.
   - `row_map` values are in `[0, len(parent))`.
5. **Column map.** The keys of `col_map` equal `list(child.columns)`, in the same order.
6. **Labels.** `labels` is never empty.
7. **Steps.** `steps` has one `Step` per mutation applied. Each `Step.params` must:
   - pass `json.dumps`,
   - contain only the keyword arguments,
   - **never contain a cell value**. Value mappings go in `Transform.params` only, which is never written to committed files.
8. **Untouched columns.** Columns a mutation does not touch keep their values and dtype exactly.
9. **Missing values.** In a touched column, missing values stay missing. The only exceptions are `filter_rows`, which drops them, and `one_hot`, where a missing row becomes all zeros.
10. **Row subsets.** For a ROW_SUBSET result with no other change: `child.equals(parent.iloc[row_map].reset_index(drop=True)[child.columns])`.
11. **Proper subsets.**
    - `sample_rows`, `filter_rows` and each side of `split_rows` return strictly fewer rows than the parent.
    - `drop_columns` must drop at least one column and keep at least one.

## Output dtypes
| Function | Output dtype |
|---|---|
| `round_numeric` | Integer input with a whole-number `step` keeps its dtype if every rounded value still fits in it. If one does not fit (for example `int8` 125 rounded to 10 gives 130), the column widens to `int64`, or to `Int64` for a nullable integer column. Any other input gives `float64`. |
| `scale_numeric`, `standardize`, `add_gaussian_noise` | `float64` |
| `bin_numeric`, `integer_encode` | `Int64` (nullable) |
| `recode_categories`, `change_target(mode="relabel")` | `string` |
| `one_hot` columns | `int64` |
| `change_target(mode="binarize")` | `int64` |
| `change_target(mode="merge")` | same dtype as the input |
| `add_id_column` | `int64`, unique |

## Errors
| Error | When |
|---|---|
| `KeyError` | A named column is not in the table. |
| `TypeError` | A numeric mutation gets a non-numeric column. A category mutation (`recode_categories`, `integer_encode`, `one_hot`) gets a **float** column. Integer columns are valid categories: many tables store categories as integer codes. |
| `ValueError` (input table) | The input has 0 rows or 0 columns. A row-subset mutation gets fewer than 2 rows. |
| `ValueError` (params) | A parameter is out of range. Examples: `frac` not in (0, 1), `step` <= 0, `factor` == 0, `n_bins` < 2. |
| `ValueError` (impossible result) | The result would be empty or would not be a proper subset. |
| `ValueError` (constant column) | `standardize`, `add_gaussian_noise` or `bin_numeric` gets a column whose non-missing values are all equal. |
| `ValueError` (empty column) | A value mutation (`filter_rows`, `round_numeric`, `scale_numeric`, `standardize`, `bin_numeric`, `recode_categories`, `integer_encode`, `one_hot`, `add_gaussian_noise`) gets a column with no non-missing values. A silent no-op would still carry a label. |
| `ValueError` (classes) | `change_target` gets a target with missing values. `"merge"` needs at least 3 classes; `"binarize"` and `"relabel"` need at least 2. |
| `ValueError` (name clash) | A new column name already exists (`add_id_column`, `one_hot`). |
| `ValueError` (merge input) | `concat_rows` gets fewer than 2 parents, or parents with different column sets. |
| `ValueError` (compose) | `compose` gets an empty `steps` list. |

## Edge cases the tests cover
- NaN in numeric columns, and `pd.NA` in string columns.
- Unicode category values and Unicode column names.
- A one-row table: row-subset mutations raise.
- A constant column.
- A column with a single category (`filter_rows` raises).
- Ties at the quantile threshold.
- Very large and very small magnitudes for `round_numeric` and `scale_numeric`.

## Out of scope here
- Choosing *which* column or mutation to apply. The generator does that.
- Hard negatives such as the "false friend" table. The generator builds those.
- Writing any file.
