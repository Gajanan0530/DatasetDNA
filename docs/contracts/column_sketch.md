# Contract: `datasetdna/fingerprint/column_sketch.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_column_sketch.py` and `tests/property/test_column_sketch_props.py` (skipped until the file exists; `make test-owner` runs them strictly). Brief: `docs/briefs/column_sketch.md`.

## 1. Purpose
Squeeze one canonical column into a small, fixed-size, one-way summary. The summary can estimate how much of one column's value set appears in another's (containment), also after rounding. It also carries cheap statistics for column matching. It uses only `hashing.py` (loop 2) and `canonical/types.py` (loop 1). Packing a whole table into the size budget is loop 4's job (D-027). This module only reports its exact size and takes `k` as a setting.

## 2. Constants and types
| Name | Value | Meaning |
|---|---|---|
| `DEFAULT_K` | `128` | Default sketch size: MinHash slots, or bottom-k length. |
| `EMPTY_SLOT` | `2**64 - 1` | MinHash slot value for an empty set. |
| `QUANTILE_POINTS` | `tuple(i / 20 for i in range(1, 20))` | 0.05 to 0.95 in steps of 0.05: 19 points, without the minimum and maximum. |
| `N_PATTERNS` | `8` | Most common value shapes kept. |
| `COLUMN_OVERHEAD_BYTES` | `64` | Fixed size counted per column sketch. |
| `VALUE_SKETCH_OVERHEAD_BYTES` | `16` | Fixed size counted per value-set sketch. |

### `class SketchMethod(StrEnum)`
`MINHASH = "minhash"`, `BOTTOMK = "bottomk"`.

### `@dataclass(frozen=True) class ValueSketch`
| Field | Type | Meaning |
|---|---|---|
| `method` | `SketchMethod` | How `values` was built. |
| `k` | `int` | The k it was built with. |
| `n_distinct` | `int` | Distinct non-missing hashes in the set, counted exactly. |
| `values` | `tuple[int, ...]` | MinHash: exactly `k` slots. Bottom-k: the `min(k, n_distinct)` smallest hashes, ascending. |

### `@dataclass(frozen=True) class ColumnSketch`
| Field | Type | Meaning |
|---|---|---|
| `name` | `str` | `info.name`. |
| `kind` | `ColumnKind` | `info.kind`. |
| `n_rows` | `int` | `len(values)`. |
| `null_rate` | `float` | Missing values divided by `n_rows`; `0.0` when `n_rows == 0`. |
| `n_distinct` | `int` | `info.n_distinct`. |
| `decimals` | `int \| None` | `info.decimals`. |
| `sensitive` | `bool` | `info.low_cardinality`. Sensitive columns stay out of any public release. |
| `exact` | `ValueSketch` | Sketch of the exact values. |
| `rounded` | `tuple[tuple[float, ValueSketch], ...]` | `(step, sketch)` per ladder step, steps ascending. Empty unless NUMERIC with resolutions on. |
| `quantiles` | `tuple[float, ...] \| None` | NUMERIC: `numeric_quantiles`. Otherwise `None`. |
| `decimal_hist` | `tuple[float, ...] \| None` | NUMERIC: `decimal_histogram`. Otherwise `None`. |
| `patterns` | `tuple[tuple[int, float], ...]` | CATEGORICAL and TEXT: `pattern_signature`. Otherwise `()`. |

Method `size_bytes() -> int`, exactly:
`COLUMN_OVERHEAD_BYTES`
`+` for each value sketch (`exact` and every one in `rounded`): `VALUE_SKETCH_OVERHEAD_BYTES + 8 * len(sketch.values)`
`+ 8 * len(quantiles or ())`
`+ 8 * len(decimal_hist or ())`
`+ 16 * len(patterns)`.

## 3. Functions

### `mix64(x: np.ndarray) -> np.ndarray`
`x` is a `uint64` array. Returns a new `uint64` array of the same shape. Element-wise, with all arithmetic modulo `2**64` (the SplitMix64 finalizer):
1. `z = x + 0x9E3779B97F4A7C15`
2. `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`
3. `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`
4. return `z ^ (z >> 31)`

Known answers (`mix64(0)` is also the first output of the published SplitMix64 generator with seed 0, so you can cross-check it):

| `x` | `mix64(x)` |
|---|---|
| `0` | `16294208416658607535` |
| `1` | `10451216379200822465` |
| `2` | `10905525725756348110` |
| `12345` | `2454886589211414944` |
| `2**64 - 1` | `16490336266968443936` |

### `minhash_signature(hashes: np.ndarray, k: int) -> tuple[int, ...]`
`hashes` is a `uint64` array, in any order, possibly with repeats and `MISSING_HASH` (0). Let `S` be its distinct non-zero values, and `SEED_i = mix64(i)` for `i` in `0 .. k-1`. Returns `k` Python ints: slot `i` is `min(mix64(h ^ SEED_i) for h in S)`. If `S` is empty, every slot is `EMPTY_SLOT`. Raises `ValueError` if `k < 1`.

Known answers, with `k = 4`: `[1, 2, 3]` gives `(627405149472732430, 9716232063330790915, 10842689389309339473, 2554043094958247610)`, and `[10**18, 7]` gives `(1003420691712130019, 8539534861681033356, 1988111358474182198, 10584862655508060358)`.

### `bottom_k(hashes: np.ndarray, k: int) -> tuple[int, ...]`
Same input rules. Returns the `min(k, |S|)` smallest values of `S`, ascending, as Python ints. Raises `ValueError` if `k < 1`.

### `value_sketch(hashes: np.ndarray, method: SketchMethod, k: int) -> ValueSketch`
`n_distinct = |S|`. `values` is `minhash_signature(hashes, k)` or `bottom_k(hashes, k)`. Raises `ValueError` if `k < 1`.

### `estimate_jaccard(a: ValueSketch, b: ValueSketch) -> float`
### `estimate_containment(a: ValueSketch, b: ValueSketch) -> float`
Containment means "how much of `a`'s set is in `b`'s": `|A ∩ B| / |A|`. Both functions raise `ValueError` if `a` and `b` differ in `method` or `k`. Both return a float in `[0.0, 1.0]`. Both return `0.0` if `a.n_distinct == 0` or `b.n_distinct == 0`.

**MinHash:**
- `J` = the fraction of slots `i` with `a.values[i] == b.values[i]`. `estimate_jaccard` returns `J`.
- `estimate_containment` returns `min(1.0, J * (nA + nB) / ((1 + J) * nA))`, with `nA = a.n_distinct` and `nB = b.n_distinct`.

**Bottom-k:**
- A sketch is **complete** when `n_distinct <= k`. It then holds its whole set.
- Its threshold `t` is `EMPTY_SLOT` when complete; otherwise it is its largest value, `values[-1]`.
- Let `t = min(t_a, t_b)`, `A' = {h in a.values : h <= t}` and `B' = {h in b.values : h <= t}`.
- `estimate_containment` returns `|A' ∩ B'| / |A'|`, or `0.0` if `A'` is empty.
- `estimate_jaccard` returns `|A' ∩ B'| / |A' ∪ B'|`, or `0.0` if the union is empty.
- So when both sketches are complete, both estimates are **exact**.

### `value_shape(text: str) -> str`
Map each character, then collapse every run of identical output characters into one:

| Character | Becomes |
|---|---|
| a letter with `isupper()` | `A` |
| a letter with `islower()` | `a` |
| any other letter (`isalpha()`, no case, e.g. CJK) | `L` |
| a digit (`isdecimal()`) | `9` |
| whitespace (`isspace()`) | a single space |
| anything else | itself |

| Input | Shape |
|---|---|
| `"Paris"` | `"Aa"` |
| `"AB-123"` | `"A-9"` |
| `"東京"` | `"L"` |
| `"hello world"` | `"a a"` |
| `"e.g."` | `"a.a."` |
| `"  "` | `" "` |
| `""` | `""` |
| `"x--y"` | `"a-a"` |

### `pattern_signature(values: pd.Series, salt: str, n: int = N_PATTERNS) -> tuple[tuple[int, float], ...]`
`values` is a `"string"` column. For each non-missing value, take `value_shape`. For each distinct shape, compute `(hash_value(shape, salt), count / non_missing)`. Sort by fraction descending, then hash ascending. Keep the first `n`. If there are no non-missing values, return `()`.

### `numeric_quantiles(values: np.ndarray) -> tuple[float, ...]`
`values` are finite float64 numbers. Returns `np.quantile(values, QUANTILE_POINTS, method="linear")` as 19 Python floats. An empty array returns `()`.

### `decimal_histogram(values: np.ndarray) -> tuple[float, ...]`
`values` are finite float64 numbers. Returns `MAX_DECIMALS + 1` floats: entry `d` is the fraction of values `v` with `decimal_places(np.array([v])) == d` (loop 1's function). An empty array returns all zeros.

### `sketch_column(values: pd.Series, info: ColumnInfo, *, salt: str, method: SketchMethod = SketchMethod.BOTTOMK, k: int = DEFAULT_K, resolutions: bool = True, max_levels: int = DEFAULT_MAX_LEVELS) -> ColumnSketch`
`values` is one column of `CanonicalTable.data`, and `info` is its `ColumnInfo`. The index of `values` is ignored.
1. Raise `ValueError` if `info.kept` is False, `k < 1` or `max_levels < 0`.
2. `exact = value_sketch(hash_column(values, salt), method, k)`.
3. If `info.kind` is NUMERIC and `resolutions` is True: for each `step` in `resolution_ladder(info.decimals, max_abs, max_levels)`, add `(step, value_sketch(hash_column_rounded(values, step, salt), method, k))`. Here `max_abs` is the largest absolute non-missing value, as a float. Otherwise `rounded = ()`.
4. NUMERIC: `quantiles` and `decimal_hist` come from the non-missing values as float64. Other kinds: both `None`.
5. CATEGORICAL and TEXT: `patterns = pattern_signature(values, salt)`. Other kinds: `()`.
6. The other fields are copied as in section 2.

## 4. Invariants (all tested)
1. **Row-order free:** shuffling the rows of `values` gives an equal `ColumnSketch`, down to every float.
2. **Deterministic:** the same input and salt always give the same sketch. The known answers above hold on every machine.
3. **MinHash merges:** `minhash_signature` of the union of two arrays is the slot-wise minimum of their two signatures.
4. **Bottom-k merges:** `bottom_k(A ∪ B, k) == bottom_k(bottom_k(A, k) ∪ bottom_k(B, k), k)`.
5. **Identical sets:** both estimators return `1.0`. **Disjoint sets** (no shared hash): both return `0.0`.
6. **Complete bottom-k sketches are exact:** if both sets have at most `k` values, the estimates equal the true Jaccard and containment.
7. **Direction:** if A is a small subset of B, `estimate_containment(a, b)` is near 1, and `estimate_containment(b, a)` is near `|A| / |B|`.
8. **Salted:** a different salt changes `exact.values`.
9. **One-way:** no raw text value appears anywhere in a sketch of a CATEGORICAL or TEXT column.
10. **Golden example:** with bottom-k, `estimate_containment(B.income.exact, A.income at step 1000) == 1.0`, and the same for D at step 500.

## 5. Not in this module
- Choosing `k` to fit the table budget, and which columns get rounded levels: `table_sketch.py`, loop 4 (D-027).
- Row sampling: `row_sketch.py`, loop 4.
- Turning estimates into pair features: Phase 4.
