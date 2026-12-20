# Contract: `datasetdna/canonical/types.py` and `datasetdna/canonical/canonicalize.py` (v1.2)

Owner writes both files. Tests: `tests/unit/test_canonical.py`, `tests/property/test_canonical_props.py` (skipped until the files exist; `make test-owner` runs them strictly). Brief: `docs/briefs/canonical.md`.

## 1. Purpose
Turn any pandas table into one standard form, plus a description of every column, so that two tables holding the same data compare equal whatever the file format, dtype or text spacing. Later phases hash the canonical form (Phase 2 fingerprints) and compare columns (Phase 3 aligner).

## 2. `types.py`

### Constants
| Name | Value | Meaning |
|---|---|---|
| `MAX_CATEGORIES` | `50` | A text column with at most this many distinct values is CATEGORICAL. Also the low-cardinality limit. |
| `MAX_DECIMALS` | `10` | Upper bound returned by `decimal_places`. |
| `MISSING_TOKENS` | `frozenset({"", "?", "na", "n/a", "nan", "null", "none"})` | Compared after `strip()` and `lower()`. |
| `NUMBER_PATTERN` | see `clean_column` | Text that counts as a number. |
| `ID_NAME_TOKENS` | `frozenset({"id", "uuid", "idx", "index", "key"})` | See `looks_like_id_name`. |
| `DROPPED_KINDS` | `frozenset({ColumnKind.ID, ColumnKind.CONSTANT, ColumnKind.EMPTY})` | Kinds that `canonicalize` removes from the data. |

### `class ColumnKind(StrEnum)`
Members, with string values equal to their names: `NUMERIC`, `CATEGORICAL`, `TEXT`, `BOOLEAN`, `ID`, `CONSTANT`, `EMPTY`.

### `@dataclass(frozen=True) class ColumnInfo`
| Field | Type | Meaning |
|---|---|---|
| `name` | `str` | Normalized name (`normalize_name`). |
| `kind` | `ColumnKind` | See section 4. |
| `n_missing` | `int` | Missing values after cleaning. |
| `n_distinct` | `int` | Distinct non-missing values after cleaning. |
| `decimals` | `int \| None` | `decimal_places` of the non-missing values for NUMERIC; `None` for every other kind. |
| `low_cardinality` | `bool` | True for BOOLEAN; for NUMERIC and CATEGORICAL, True when `n_distinct <= max_categories` (the parameter passed to `canonicalize`, default `MAX_CATEGORIES`); False otherwise. Low-cardinality columns are privacy-sensitive (spec non-negotiable 3). |

Property `kept -> bool`: `kind not in DROPPED_KINDS`.

### Functions
- **`normalize_text(value: str) -> str | None`**
  1. Unicode NFC.
  2. `strip()` leading and trailing whitespace.
  3. Collapse every internal run of whitespace (`\s+`) to one space.
  4. Return `None` if the result, lowercased, is in `MISSING_TOKENS`.
  Case is kept: a change of case may be a real recode.
- **`normalize_name(name: object) -> str`**: `str(name)`, then NFC, strip and whitespace collapse as above. Never returns `None`. An empty result stays `""`.
- **`looks_like_id_name(name: str) -> bool`**: split the name into lowercase tokens at non-alphanumeric characters, at lower-to-upper camelCase boundaries, and between letters and digits. True if the last token is in `ID_NAME_TOKENS`, or the tokens are exactly `["unnamed", "0"]`. Examples:

  | Name | Result |
  |---|---|
  | `row_id` | True |
  | `customerID` | True |
  | `Id` | True |
  | `Unnamed: 0` | True |
  | `index` | True |
  | `paid` | False |
  | `valid` | False |
  | `idea` | False |
  | `id_number` | False |
  | `income` | False |
- **`decimal_places(values: np.ndarray, max_decimals: int = MAX_DECIMALS) -> int`**: `values` are finite float64 numbers. Returns the smallest `d` in `0..max_decimals` such that for every value `v`, `abs(round(v, d) - v) <= 1e-12 * max(1.0, abs(v))`. If no such `d` exists, returns `max_decimals`. An empty array returns `0`. Examples:

  | Input | Result |
  |---|---|
  | `[1.0, 2.0]` | 0 |
  | `[0.1, 0.2]` | 1 |
  | `[1.5, 2.25]` | 2 |
  | `[1/3]` | `max_decimals` |
  | `[123456.789]` | 3 |
- **`infer_kind(values: pd.Series, name: str, *, max_categories: int = MAX_CATEGORIES) -> ColumnKind`**: `values` is a *cleaned* column (section 3), whose dtype is one of `"Int64"`, `"float64"`, `"boolean"` and `"string"`. Rules apply in order; the first match wins:
  1. No non-missing values: **EMPTY**.
  2. Exactly one distinct non-missing value: **CONSTANT**.
  3. Dtype `"boolean"`, or dtype `"Int64"` with every non-missing value in {0, 1}: **BOOLEAN**.
  4. **ID** if all of these hold:
     - no missing values;
     - every value is distinct;
     - the dtype is `"Int64"` or `"string"`;
     - either `looks_like_id_name(name)`, or the dtype is `"Int64"` with at least 20 values that form one consecutive run (`max - min + 1 == count`).
  5. Dtype `"Int64"` or `"float64"`: **NUMERIC**.
  6. Dtype `"string"` with `n_distinct <= max_categories`: **CATEGORICAL**.
  7. Otherwise: **TEXT**.

## 3. `canonicalize.py`

### `clean_column(values: pd.Series) -> pd.Series`
Returns a new series with the same length and index, and one of four dtypes:
- **Boolean input:** returned as `"boolean"`, with `<NA>` for missing. Boolean input means a `bool` or `"boolean"` dtype, or an `object` column with at least one non-missing value, where every non-missing value is a Python `bool` or a numpy `bool_`. Parquet delivers a true/false column with missing values in this `object` form. An `object` column that mixes booleans with anything else, such as `[True, 1]`, is not boolean input; it takes the text path.
- **Numeric input** (integer, float, nullable `Int*` or `Float*`):
  1. Non-finite values (NaN, +inf, -inf) become missing.
  2. `-0.0` becomes `0.0`.
  3. Values of any float dtype narrower than 64 bits (`float16`, `float32`, `Float32`) are first converted through their shortest text form, so float32 `0.1` and float16 `0.1` both become float64 `0.1`.
- **Text or object input:** each non-missing value goes through `str()`, then `normalize_text`. If every remaining non-missing value fully matches `NUMBER_PATTERN = r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"`, and there is at least one, the column is numeric: parse with `float()` and apply the numeric steps above. The pattern rejects `"inf"`, `"1_000"`, `"1,000"` and hex, which `float()` alone would accept or which are ambiguous. Otherwise it is `"string"`, holding the normalized text, with `<NA>` for missing.
- **Numeric output dtype:** if every non-missing value is a whole number with absolute value below `2**53`, the dtype is `"Int64"` (with `<NA>` for missing). Otherwise it is `"float64"` (with `NaN` for missing).

An all-missing input of any dtype returns `"float64"` (all `NaN`) for numeric input, and `"string"` (all `<NA>`) otherwise.

### `@dataclass(frozen=True) class CanonicalTable`
| Field | Type | Meaning |
|---|---|---|
| `data` | `pd.DataFrame` | Kept columns only, in original column order, with normalized names. `RangeIndex` from 0. Rows in the input order, none added or removed. |
| `columns` | `tuple[ColumnInfo, ...]` | One per **input** column, in input order, including dropped ones. |
| `n_rows` | `int` | `len(input)`. |

### `canonicalize(df: pd.DataFrame, *, max_categories: int = MAX_CATEGORIES) -> CanonicalTable`
1. Raise `ValueError` if two input columns share a normalized name, which includes exact duplicates.
2. For each column: `clean_column`, then `infer_kind`, then fill its `ColumnInfo`.
3. Build `data` from the kept columns, with each kind's dtype:

   | Kind | dtype |
   |---|---|
   | NUMERIC, `decimals == 0` | `"Int64"` |
   | NUMERIC, `decimals > 0` | `"float64"` |
   | BOOLEAN | `"boolean"` (0 becomes False, 1 becomes True) |
   | CATEGORICAL, TEXT | `"string"` |

4. Never modify `df`.

## 4. Invariants (all tested)
1. **Deterministic:** the same input gives an equal `CanonicalTable` every time.
2. **Row-order free:** shuffling the input rows gives the same `columns` and the same `data` shuffled in the same way.
3. **Column-order free:** shuffling the input columns gives the same set of `ColumnInfo` and the same column-to-values mapping in `data`.
4. **Idempotent:** `canonicalize(canonicalize(df).data).data` equals `canonicalize(df).data`.
5. **Representation-free:** each pair in the table below canonicalizes to equal `data`:

   | Value A | Value B |
   |---|---|
   | `int64` | the same values as `float64` (`1` and `1.0`) |
   | text `" Paris "` | `"Paris"` |
   | NFC `"é"` | NFD `"é"` |
   | float32 `0.1` | float64 `0.1` |
   | float16 `0.1` | float64 `0.1` |
   | `object` column with `True`, `False`, `None` | `"boolean"` column with `True`, `False`, `<NA>` |
   | object column with `1`, `"2"`, `None` | `Int64` column with `1`, `2`, `<NA>` |
   | `-0.0` | `0.0` |

6. **No dropped kind in `data`;** `data.columns == [c.name for c in columns if c.kept]`.
7. **Row count kept:** `len(data) == n_rows == len(df)`.

## 5. Edge cases (all tested)
- Empty frame (0 rows): every column is EMPTY and dropped; `data` has 0 rows and 0 columns.
- Frame with 0 columns: `data` is empty, and `columns == ()`.
- Unicode column names and values, with emoji and CJK.
- Missing tokens in any case (`"NA"`, `"Null"`, `"?"`), and whitespace-only strings.
- Numbers as text, including `"1e3"` and `" -2.5 "`. A text column containing `"inf"` stays text.
- Integers at or above `2**53` stay `float64`.
- The golden example (`tests/golden/`): in A, `age` and `income` are NUMERIC with 0 decimals, `city` is CATEGORICAL and `bought` is BOOLEAN. In B, `row_id` is ID and dropped.
EOF
echo ok
## Revisions
- **v1.1 (2026-12-20):** `low_cardinality` uses the `max_categories` parameter, not the fixed constant. The owner found the mismatch: `test_max_categories_parameter` already required the parameter, and the contract text was wrong.
- **v1.2 (2026-12-20, owner agreed):** from review round 1. A boolean column with missing values, which Parquet delivers as `object` holding `True`, `False` and `None`, is cleaned to `"boolean"`. Before this it came out CATEGORICAL, while the same column without missing values came out BOOLEAN. Any float narrower than 64 bits, float16 included, goes through its shortest text form, like float32.
