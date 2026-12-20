# Contract: `datasetdna/fingerprint/row_sketch.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_row_sketch.py` and `tests/property/test_row_sketch_props.py` (skipped until the file exists; `make test-owner` runs them strictly). Brief: `docs/briefs/row_and_table_sketch.md`.

## 1. Purpose
Keep a small, content-chosen sample of whole rows, as salted hashes, so that row overlap between two tables can be estimated. The same rows are picked in a parent and in its shuffled, row-sampled, column-dropped or rounded child. Decisions: D-028 (coarse and exact hashes) and D-023 (two sampling modes).

## 2. Constants and types
| Name | Value | Meaning |
|---|---|---|
| `ROW_SEED` | `0x243F6A8885A308D3` | Mixed into anchor hashes before scoring. |
| `ANCHOR_SIG_FIGS` | `2` | Significant figures kept in a numeric anchor value. |
| `DEFAULT_ROW_RATE` | `1 / 16` | Default rate for `RowSampling.RATE`. |
| `DEFAULT_MAX_ROWS` | `256` | Default cap on kept rows. |
| `ROW_SKETCH_OVERHEAD_BYTES` | `64` | Fixed size counted per row sketch. |
| `NO_THRESHOLD` | `-1` | Threshold of a sketch that keeps no rows by construction (`max_rows == 0`). |

### `class RowSampling(StrEnum)`
- `RATE = "rate"`: D2's anchor rows. Base threshold `rate_threshold(rate)`.
- `BOTTOM = "bottom"`: D3's threshold rows. Base threshold `2**64 - 1`, so only `max_rows` limits the sample.

### `@dataclass(frozen=True) class RowRecord`
| Field | Type | Meaning |
|---|---|---|
| `score` | `int` | The row's score (section 3). |
| `exact` | `tuple[int, ...]` | `hash_column` value of each column in `RowSketch.columns`, in that order; `MISSING_HASH` where missing. |
| `coarse` | `tuple[int, ...]` | Anchor hash of each column, same order; `MISSING_HASH` where missing. |

### `@dataclass(frozen=True) class RowSketch`
| Field | Type | Meaning |
|---|---|---|
| `sampling` | `RowSampling` | Mode used. |
| `columns` | `tuple[str, ...]` | Names of all columns of `table.data`, in order. |
| `anchor_columns` | `tuple[str, ...]` | The subset used for scoring, same order. |
| `n_rows` | `int` | `table.n_rows`. |
| `n_scored` | `int` | Rows that have a score. |
| `threshold` | `int` | Every scored row with `score <= threshold` is in `rows`, and no other row. |
| `rows` | `tuple[RowRecord, ...]` | Sorted by `(score, exact, coarse)`. |

Method `size_bytes() -> int` = `ROW_SKETCH_OVERHEAD_BYTES + len(rows) * (8 + 16 * len(columns))`.

## 3. Functions

### `anchor_value(x: float) -> float`
`x` is finite. Rounds `x` to `ANCHOR_SIG_FIGS` significant figures, half away from zero:
1. If `x == 0`, return `0.0`.
2. `e` = the exponent in `f"{abs(x):.17e}"` (the part after `e`, as an int). Don't use `math.log10`.
3. `step = float(f"1e{e - ANCHOR_SIG_FIGS + 1}")`. If `step == 0.0` (underflow), return `float(x)`.
4. Return `round_to_step(x, step)` (loop 2).

| `x` | Result |
|---|---|
| `12345` | `12000.0` |
| `12500` | `13000.0` |
| `-12345` | `-12000.0` |
| `0.012345` | `0.012` |
| `7` | `7.0` |
| `99.5` | `100.0` |
| `3.14159` | `3.1` |
| `1234567` | `1200000.0` |
| `0` | `0.0` |

### `rate_threshold(rate: float) -> int`
`min(2**64 - 1, int(rate * 2**64))`. Raises `ValueError` unless `0 < rate <= 1`.

### `anchor_hashes(values: pd.Series, kind: ColumnKind, salt: str) -> np.ndarray`
A `uint64` array, one entry per row. NUMERIC: `hash_value(anchor_value(float(v)), salt)` for each non-missing `v`. Every other kind: `hash_column(values, salt)`. `MISSING_HASH` where missing. The index is ignored.

### `sketch_rows(table: CanonicalTable, *, salt: str, sampling: RowSampling = RowSampling.BOTTOM, rate: float = DEFAULT_ROW_RATE, max_rows: int = DEFAULT_MAX_ROWS) -> RowSketch`
1. Raise `ValueError` if `max_rows < 0`, or if `rate` is not in `(0, 1]`.
2. `columns` = the columns of `table.data`. `anchor_columns` = those whose `ColumnInfo` has `low_cardinality == False`. Find each `ColumnInfo` by name in `table.columns`.
3. For each column: `exact` hashes from `hash_column`, `coarse` hashes from `anchor_hashes`.
4. **Score** of a row: the minimum of `mix64(h ^ ROW_SEED)` (loop 3) over its non-missing coarse hashes `h` in the anchor columns. A row with no such hash has no score and is never kept.
5. `base` = `rate_threshold(rate)` for RATE, or `2**64 - 1` for BOTTOM. Let `s` be the scores `<= base`, sorted ascending.
   - If `max_rows == 0`: `threshold = NO_THRESHOLD`, and no row is kept.
   - Else if `len(s) <= max_rows`: `threshold = base`.
   - Else: `threshold = s[max_rows] - 1`, one below the first score that doesn't fit. Ties are never split, so fewer than `max_rows` rows may be kept.
6. Keep every scored row with `score <= threshold`, as a `RowRecord`. Sort by `(score, exact, coarse)`.

### `estimate_row_containment(child: RowSketch, parent: RowSketch, column_map: Mapping[str, str], coarse: Collection[str] = ()) -> float`
Estimates the share of the child's rows that also appear in the parent.
1. Raise `ValueError` if `column_map` is empty, if a key is not in `child.columns`, if a value is not in `parent.columns`, or if a name in `coarse` is not a key of `column_map`.
2. `t = min(child.threshold, parent.threshold)`.
3. A row's **key** is the tuple, over `column_map` in its iteration order, of its hash in that column: the `coarse` hash for child columns listed in `coarse`, otherwise the `exact` hash. Parent rows use the mapped parent column.
4. `C` = child rows with `score <= t`. If `C` is empty, return `0.0`.
5. Return the share of rows in `C` whose key equals the key of some parent row with `score <= t`.

## 4. Invariants (all tested)
1. **Row-order free:** shuffling the input rows gives an equal `RowSketch`.
2. **Deterministic, and salted:** same input and salt, same sketch; another salt changes every hash.
3. **Row subsets are found:** if the child is a row subset of the parent, with the same columns, the estimate is exactly `1.0` (when the child keeps any row).
4. **Column drops don't break it:** if the child is a row subset that also lost columns, mapping the remaining columns still gives exactly `1.0`.
5. **Threshold rule:** no tie is split, `len(rows) <= max_rows`, and every kept row has `score <= threshold`.
6. **One-way:** no raw text value appears in a row sketch.
7. **Golden example:** B's rows are found in A at least 90% of the time when `income` is compared with coarse hashes, and C (the false friend) is found in A less than 20% of the time.
