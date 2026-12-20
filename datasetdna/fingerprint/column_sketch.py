"""Small, fixed-size, one-way summaries of one canonical column.

Contract: docs/contracts/column_sketch.md (v1.0).

Design choices:
1. ``mix64`` is the SplitMix64 finalizer, run only on ``uint64`` arrays.
   Numpy ``uint64`` arrays wrap silently on overflow (what this needs); a
   plain Python int mixed into the arithmetic can silently upcast the array
   to ``float64`` and ruin every hash, so every constant is wrapped as
   ``np.uint64(...)``.
2. ``MISSING_HASH`` (0) is never a real value: both sketches drop it before
   building a set, and ``n_distinct`` is counted only after dropping it.
3. ``estimate_containment(a, b)`` is directional: "how much of a is in b".
   Swapping the arguments changes the answer.
4. Packing a whole table into a size budget, and choosing ``k`` for that, is
   loop 4's job (``table_sketch.py``, D-027). This module only takes ``k``
   as a setting and reports its own exact size via ``size_bytes()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

from datasetdna.canonical.types import (
    MAX_DECIMALS,
    ColumnInfo,
    ColumnKind,
    decimal_places,
)
from datasetdna.fingerprint.hashing import (
    DEFAULT_MAX_LEVELS,
    hash_column,
    hash_column_rounded,
    hash_value,
    resolution_ladder,
)

DEFAULT_K = 128
EMPTY_SLOT = 2**64 - 1
QUANTILE_POINTS: tuple[float, ...] = tuple(i / 20 for i in range(1, 20))
N_PATTERNS = 8
COLUMN_OVERHEAD_BYTES = 64
VALUE_SKETCH_OVERHEAD_BYTES = 16

_MIX64_C1 = np.uint64(0x9E3779B97F4A7C15)
_MIX64_C2 = np.uint64(0xBF58476D1CE4E5B9)
_MIX64_C3 = np.uint64(0x94D049BB133111EB)
_SHIFT_30 = np.uint64(30)
_SHIFT_27 = np.uint64(27)
_SHIFT_31 = np.uint64(31)


class SketchMethod(StrEnum):
    MINHASH = "minhash"
    BOTTOMK = "bottomk"


@dataclass(frozen=True)
class ValueSketch:
    method: SketchMethod
    k: int
    n_distinct: int
    values: tuple[int, ...]


@dataclass(frozen=True)
class ColumnSketch:
    name: str
    kind: ColumnKind
    n_rows: int
    null_rate: float
    n_distinct: int
    decimals: int | None
    sensitive: bool
    exact: ValueSketch
    rounded: tuple[tuple[float, ValueSketch], ...] = field(default_factory=tuple)
    quantiles: tuple[float, ...] | None = None
    decimal_hist: tuple[float, ...] | None = None
    patterns: tuple[tuple[int, float], ...] = field(default_factory=tuple)

    def size_bytes(self) -> int:
        total = COLUMN_OVERHEAD_BYTES
        for vs in (self.exact, *(vs for _, vs in self.rounded)):
            total += VALUE_SKETCH_OVERHEAD_BYTES + 8 * len(vs.values)
        total += 8 * len(self.quantiles or ())
        total += 8 * len(self.decimal_hist or ())
        total += 16 * len(self.patterns)
        return total


def mix64(x: np.ndarray) -> np.ndarray:
    """The SplitMix64 finalizer, element-wise over a ``uint64`` array."""
    z = np.asarray(x, dtype=np.uint64) + _MIX64_C1
    z = (z ^ (z >> _SHIFT_30)) * _MIX64_C2
    z = (z ^ (z >> _SHIFT_27)) * _MIX64_C3
    return z ^ (z >> _SHIFT_31)


def _distinct_nonzero(hashes: np.ndarray) -> np.ndarray:
    """The distinct non-zero (non-missing) values of a uint64 hash array, sorted."""
    s = np.unique(np.asarray(hashes, dtype=np.uint64))
    nonzero: np.ndarray = s[s != 0]
    return nonzero


def minhash_signature(hashes: np.ndarray, k: int) -> tuple[int, ...]:
    """``k``-slot MinHash signature: slot ``i`` is the smallest ``mix64(h ^ mix64(i))``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    s = _distinct_nonzero(hashes)
    if s.size == 0:
        return (EMPTY_SLOT,) * k
    seeds = mix64(np.arange(k, dtype=np.uint64))
    # One seed at a time: an m-by-k table (m = distinct values) would need
    # several GB at the row/k caps this project allows. This keeps memory
    # at O(m), independent of k, at the cost of k passes over m instead of one.
    slots = np.empty(k, dtype=np.uint64)
    for i in range(k):
        slots[i] = mix64(s ^ seeds[i]).min()
    return tuple(int(v) for v in slots)


def bottom_k(hashes: np.ndarray, k: int) -> tuple[int, ...]:
    """The ``min(k, |S|)`` smallest distinct non-zero hashes, ascending."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    return tuple(int(v) for v in _distinct_nonzero(hashes)[:k])


def value_sketch(hashes: np.ndarray, method: SketchMethod, k: int) -> ValueSketch:
    """A ``ValueSketch`` of ``hashes``, built with ``method`` at size ``k``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    arr_hashes = np.asarray(hashes, dtype=np.uint64)
    n_distinct = int(_distinct_nonzero(arr_hashes).size)
    if method == SketchMethod.MINHASH:
        values = minhash_signature(arr_hashes, k)
    else:
        values = bottom_k(arr_hashes, k)
    return ValueSketch(method=method, k=k, n_distinct=n_distinct, values=values)


def _check_comparable(a: ValueSketch, b: ValueSketch) -> None:
    if a.method != b.method or a.k != b.k:
        raise ValueError(
            f"sketches must share method and k to be compared, got "
            f"({a.method!r}, {a.k!r}) vs ({b.method!r}, {b.k!r})"
        )


def _minhash_jaccard(a: ValueSketch, b: ValueSketch) -> float:
    matches = sum(1 for x, y in zip(a.values, b.values, strict=True) if x == y)
    return matches / a.k


def _bottomk_threshold(v: ValueSketch) -> int:
    return EMPTY_SLOT if v.n_distinct <= v.k else v.values[-1]


def _bottomk_restricted_sets(a: ValueSketch, b: ValueSketch) -> tuple[set[int], set[int]]:
    t = min(_bottomk_threshold(a), _bottomk_threshold(b))
    return {h for h in a.values if h <= t}, {h for h in b.values if h <= t}


def estimate_jaccard(a: ValueSketch, b: ValueSketch) -> float:
    """Estimated Jaccard similarity of the two value sets, in ``[0.0, 1.0]``."""
    _check_comparable(a, b)
    if a.n_distinct == 0 or b.n_distinct == 0:
        return 0.0
    if a.method == SketchMethod.MINHASH:
        return _minhash_jaccard(a, b)
    a_set, b_set = _bottomk_restricted_sets(a, b)
    union = a_set | b_set
    if not union:
        return 0.0
    return len(a_set & b_set) / len(union)


def estimate_containment(a: ValueSketch, b: ValueSketch) -> float:
    """Estimated fraction of ``a``'s value set that is also in ``b``'s."""
    _check_comparable(a, b)
    if a.n_distinct == 0 or b.n_distinct == 0:
        return 0.0
    if a.method == SketchMethod.MINHASH:
        j = _minhash_jaccard(a, b)
        n_a, n_b = a.n_distinct, b.n_distinct
        return min(1.0, j * (n_a + n_b) / ((1 + j) * n_a))
    a_set, b_set = _bottomk_restricted_sets(a, b)
    if not a_set:
        return 0.0
    return len(a_set & b_set) / len(a_set)


def value_shape(text: str) -> str:
    """The run-length-collapsed character shape of ``text``."""
    mapped: list[str] = []
    for ch in text:
        if ch.isalpha():
            # Case only distinguishes actual letters. A character that is not
            # a letter (isalpha() False) can still answer isupper()/islower()
            # True, e.g. the Roman numeral "Ⅷ" or the circled "Ⓐ" — those
            # fall through to "anything else" and stay themselves.
            if ch.isupper():
                mapped.append("A")
            elif ch.islower():
                mapped.append("a")
            else:
                mapped.append("L")
        elif ch.isdecimal():
            mapped.append("9")
        elif ch.isspace():
            mapped.append(" ")
        else:
            mapped.append(ch)
    out: list[str] = []
    for c in mapped:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def pattern_signature(
    values: pd.Series, salt: str, n: int = N_PATTERNS
) -> tuple[tuple[int, float], ...]:
    """The ``n`` most common value shapes of ``values``, as ``(hash, fraction)``."""
    non_missing = values[values.notna()]
    total = len(non_missing)
    if total == 0:
        return ()
    shapes = non_missing.map(value_shape)
    counts = shapes.value_counts()
    entries = [
        (hash_value(str(shape), salt), int(count) / total) for shape, count in counts.items()
    ]
    entries.sort(key=lambda p: (-p[1], p[0]))
    return tuple(entries[:n])


def numeric_quantiles(values: np.ndarray) -> tuple[float, ...]:
    """The 5%-to-95%-by-5% quantiles of ``values`` (finite float64)."""
    if values.size == 0:
        return ()
    q = np.quantile(values, QUANTILE_POINTS, method="linear")
    return tuple(float(x) for x in q)


def decimal_histogram(values: np.ndarray) -> tuple[float, ...]:
    """The fraction of ``values`` needing each decimal-place count, 0 to ``MAX_DECIMALS``."""
    if values.size == 0:
        return (0.0,) * (MAX_DECIMALS + 1)
    # A value's decimal places depend only on the value, so work on the
    # distinct values once (as loop 2's hashing cache does) and weight each
    # by how often it appears, instead of calling decimal_places per row.
    distinct, occurrences = np.unique(values, return_counts=True)
    counts = np.zeros(MAX_DECIMALS + 1, dtype=np.int64)
    for v, n in zip(distinct, occurrences, strict=True):
        counts[decimal_places(np.array([v]))] += n
    total = values.size
    return tuple(float(c) / total for c in counts)


def sketch_column(
    values: pd.Series,
    info: ColumnInfo,
    *,
    salt: str,
    method: SketchMethod = SketchMethod.BOTTOMK,
    k: int = DEFAULT_K,
    resolutions: bool = True,
    max_levels: int = DEFAULT_MAX_LEVELS,
) -> ColumnSketch:
    """Squeeze one canonical column, with its ``ColumnInfo``, into a ``ColumnSketch``."""
    if not info.kept:
        raise ValueError(f"column {info.name!r} was dropped, it cannot be sketched")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    if max_levels < 0:
        raise ValueError(f"max_levels must be >= 0, got {max_levels!r}")

    n_rows = len(values)
    n_missing = int(values.isna().sum())
    null_rate = n_missing / n_rows if n_rows else 0.0
    exact = value_sketch(hash_column(values, salt), method, k)

    rounded: tuple[tuple[float, ValueSketch], ...] = ()
    quantiles: tuple[float, ...] | None = None
    decimal_hist: tuple[float, ...] | None = None
    patterns: tuple[tuple[int, float], ...] = ()

    if info.kind == ColumnKind.NUMERIC:
        non_missing = values[values.notna()]
        floats = non_missing.to_numpy(dtype=np.float64)
        if resolutions and floats.size > 0:
            max_abs = float(np.abs(floats).max())
            ladder = resolution_ladder(info.decimals or 0, max_abs, max_levels)
            rounded = tuple(
                (step, value_sketch(hash_column_rounded(values, step, salt), method, k))
                for step in ladder
            )
        quantiles = numeric_quantiles(floats)
        decimal_hist = decimal_histogram(floats)
    elif info.kind in (ColumnKind.CATEGORICAL, ColumnKind.TEXT):
        patterns = pattern_signature(values, salt)

    return ColumnSketch(
        name=info.name,
        kind=info.kind,
        n_rows=n_rows,
        null_rate=null_rate,
        n_distinct=info.n_distinct,
        decimals=info.decimals,
        sensitive=info.low_cardinality,
        exact=exact,
        rounded=rounded,
        quantiles=quantiles,
        decimal_hist=decimal_hist,
        patterns=patterns,
    )
