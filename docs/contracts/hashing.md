# Contract: `datasetdna/fingerprint/hashing.py` (v1.2)

Owner writes the file. Tests: `tests/unit/test_hashing.py` and `tests/property/test_hashing_props.py` (skipped until the file exists; `make test-owner` runs them strictly). Brief: `docs/briefs/hashing.md`.

## 1. Purpose
Turn canonical values (the output of `canonicalize`) into salted, one-way, 64-bit hashes that are identical on every platform. Numeric columns are also hashed after rounding to each step of a resolution ladder, so rounded copies still match. Every sketch in loops 3 and 4 is built only from these hashes.

## 2. Constants
| Name | Value | Meaning |
|---|---|---|
| `DIGEST_BYTES` | `8` | BLAKE2b digest size, so every hash fits in 64 bits. |
| `MISSING_HASH` | `0` | Placed at missing positions by the column functions. No real value ever hashes to 0. |
| `STEP_MULTIPLIERS` | `(1, 2, 5)` | Multipliers of the resolution ladder. |
| `DEFAULT_MAX_LEVELS` | `12` | Default cap on the ladder's length. |

## 3. Functions

### `hash_bytes(data: bytes, salt: str) -> int`
1. Compute `hashlib.blake2b(data, digest_size=DIGEST_BYTES, key=salt.encode("utf-8")).digest()`.
2. Read the digest as a big-endian unsigned integer.
3. If the result is `0`, return `1`, so that 0 stays free for `MISSING_HASH`.

Raises `ValueError` if `salt` is empty or longer than 64 bytes in UTF-8. Returns an `int` in `1 .. 2**64 - 1`.

### `number_text(value: int | float) -> str`
The one canonical text form of a number. `value` may be a Python or numpy int or float, but not a bool.
1. If `value` is a Python or numpy **integer**, return `str(int(value))`. No float is involved, so every integer, however large, keeps its exact digits.
2. Otherwise `x = float(value)`. Raise `ValueError` if `x` is NaN or infinite.
3. If `x == 0`, return `"0"`. This covers `-0.0`.
4. If `x` is a whole number and `abs(x) < 2**53`, return `str(int(x))`.
5. Otherwise return `repr(x)`, Python's shortest round-trip form, which is the same on every platform.

Why step 1 (v1.1): a float holds whole numbers exactly only up to `2**53`. Converting a large integer to float first would merge neighbours, so distinct IDs such as `2**53` and `2**53 + 1` would share a hash. Below `2**53`, steps 1 and 4 give the same text, so `1`, `1.0` and `np.int64(1)` still agree. At or above `2**53`, an integer and a float of "the same" value may differ (`10**18` gives `"1000000000000000000"`, `1e18` gives `"1e+18"`). That is accepted: such a float has already lost its exact digits.

| Input | Output |
|---|---|
| `1`, `1.0`, `np.int64(1)` | `"1"` |
| `-0.0` | `"0"` |
| `0.1` | `"0.1"` |
| `-2.5` | `"-2.5"` |
| `1/3` | `"0.3333333333333333"` |
| `2**53 - 1` | `"9007199254740991"` |
| `2**53 + 1`, `np.int64(2**53 + 1)` | `"9007199254740993"` |
| `float(2**53)` | `"9007199254740992.0"` |
| `1e16` | `"1e+16"` |
| `1.5e-07` | `"1.5e-07"` |

### `encode_value(value: object) -> bytes`
The exact bytes that get hashed. The tag before the colon keeps types apart.

| Value | Bytes |
|---|---|
| Python `bool` or numpy `bool_` (checked **before** int) | `b"b:1"` for True, `b"b:0"` for False |
| Python or numpy int or float | `b"n:" + number_text(value).encode("utf-8")` |
| `str` | `b"s:" + value.encode("utf-8")`, with no further normalization (the canonicalizer already did it) |
| Missing (`None`, `pd.NA`, NaN) | raise `ValueError` |
| Anything else (bytes, lists, dates) | raise `TypeError` |

### `hash_value(value: object, salt: str) -> int`
`hash_bytes(encode_value(value), salt)`.

### `step_decimals(step: float) -> int`
The number of decimal places in `repr(float(step))`, with scientific notation handled. Examples:

| Step | Decimals |
|---|---|
| `0.1` | 1 |
| `0.02` | 2 |
| `500.0` | 0 |
| `1e-05` | 5 |
| `2.5e-07` | 8 |
| `1e+16` | 0 |

This is the same rule as `_decimal_places` in `benchmark/mutations.py`.

### `round_to_step(x: float, step: float) -> float`
Round to the nearest multiple of `step`, half away from zero. This is the **same arithmetic as `round_numeric` in `benchmark/mutations.py`**, so a value rounded here equals the benchmark's rounded value bit for bit. In float64:
1. `scaled = x / step`.
2. `r = sign(scaled) * floor(abs(scaled) + 0.5)`.
3. `result = round(r * step, step_decimals(step))`, using numpy's `np.round`.
4. Return `0.0` if the result is `-0.0`.

Raises `ValueError` if `step` is not a finite number above 0, or if `x` is NaN or infinite.

**Tiny steps (v1.2).** For any finite `x` and any finite `step > 0`, the result is a finite number, never NaN or infinite. This includes "subnormal" numbers (non-zero but below about `2.2e-308`). Why: step 3 is `np.round(..., decimals)`, and for a step near `1e-310`, `decimals` is about 310. numpy then multiplies by `10**310`, which overflows to infinity, and infinity divided by infinity is NaN.
- Whenever the v1.1 arithmetic gives a finite result, v1.2 gives exactly the same result, bit for bit. So invariant 9 and every known-answer value stay true, and every sketch the old code could build is unchanged.
- When it would not, the result is within `step / 2` of `x` (up to float precision) and still obeys invariant 8 (idempotent).

### `resolution_ladder(decimals: int, max_abs: float, max_levels: int = DEFAULT_MAX_LEVELS) -> tuple[float, ...]`
The rounding steps a numeric column is also hashed at.
- **Candidates:** every `s = float(f"{m}e{k}")`, for `m` in `STEP_MULTIPLIERS` and integer `k`, with `10**(-decimals) < s <= max_abs`. That means steps strictly coarser than the column's own precision, and not larger than its largest absolute value.
- **Order:** ascending.
- **Length:** only the first `max_levels`, the finest ones. This keeps a parent's and child's ladders aligned even when their largest values differ.
- **Empty result:** `()` when no candidate exists.
- **Errors:** raises `ValueError` if `decimals < 0`, `max_levels < 0`, or `max_abs` is negative, NaN or infinite.

| Call | Result |
|---|---|
| `resolution_ladder(0, 1234)` | `(2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)` |
| `resolution_ladder(2, 3.0)` | `(0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)` |
| `resolution_ladder(0, 1.0)` | `()` |
| `resolution_ladder(0, 400000)` | `(2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0)` (capped at 12) |

### `hash_column(values: pd.Series, salt: str) -> np.ndarray`
`values` is a cleaned or canonical column, of dtype `"Int64"`, `"float64"`, `"boolean"` or `"string"`.

Returns a `uint64` array with one entry per row, in row order:
- position `i` holds `hash_value(values.iloc[i], salt)` for a non-missing value;
- missing positions hold `MISSING_HASH`.

The index of `values` is ignored.

### `hash_column_rounded(values: pd.Series, step: float, salt: str) -> np.ndarray`
For dtype `"Int64"` or `"float64"` only; any other dtype raises `TypeError`. It's like `hash_column`, but each non-missing value `v` is first replaced by `round_to_step(float(v), step)`. The rounded value is encoded exactly like a plain value. So `hash_column_rounded(parent, s)` can be compared directly with `hash_column(child)` when the child was rounded to `s`.

## 4. Invariants (all tested)
1. **Deterministic and platform-free:** fixed known-answer values (section 5) hold on every machine.
2. **Representation-free:** `hash_value(1) == hash_value(1.0) == hash_value(np.int64(1))`, for every whole number below `2**53` in absolute value.
3. **Types kept apart:** `hash_value(1)`, `hash_value("1")` and `hash_value(True)` are all different.
4. **Salted:** changing the salt changes every hash. A salted hash never equals the unsalted BLAKE2b of the same bytes.
5. **Never 0** for a real value; `MISSING_HASH` exactly where values are missing.
6. **Row-order free:** permuting a column permutes its hashes the same way.
7. **Round-trip:** for finite `x`, `number_text(float(number_text(x))) == number_text(x)`.
8. **Rounding is idempotent:** `round_to_step(round_to_step(x, s), s) == round_to_step(x, s)`.
9. **Agrees with the benchmark:** for any float column and step, `round_to_step` gives exactly the values that `round_numeric` in `benchmark/mutations.py` produces.
10. **Golden example:**
    - every hash of B's `income` (rounded to 1,000) is in `hash_column_rounded(A.income, 1000.0)`;
    - every hash of D's `income` (rounded to 500) is in `hash_column_rounded(A.income, 500.0)`;
    - both steps appear in A's ladder.
11. **Integers stay distinct (v1.1):** distinct integers, of any size, always have distinct encodings.
12. **Finite for tiny steps (v1.2):** `round_to_step` returns a finite number for every finite `x` and finite `step > 0`, subnormal values included, and matches v1.1 wherever v1.1 was finite.

## 5. Known-answer values
With salt `"datasetdna-test-salt"`, `hash_value` must return the values listed in `tests/unit/test_hashing.py::KNOWN_ANSWERS`. They were computed once with Python's `hashlib`, following section 3. If any of them changes, every stored fingerprint is invalid.

## Revisions
- **v1.2 (2026-12-23, owner agreed):** a Phase 5 finding. Four test-split pairs could not be sketched: a column held a subnormal value, `anchor_value` asked `round_to_step` for a step near `1e-310`, and the result was NaN, which `number_text` refuses. `round_to_step` must now be finite for every finite input, and unchanged wherever v1.1 was finite. Train+val never hit this (Phase 3: 0 failures), so the frozen bundle is unaffected.
- **v1.1 (2026-12-20, owner agreed):** from review round 1, finding 2. `number_text` writes Python and numpy integers with `str(int(value))`, never through a float. Before this, integers at or above `2**53` lost digits, so distinct large IDs could share a hash. All known-answer values are unchanged.
