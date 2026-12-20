"""Turn any pandas table into one standard form, plus a description of every column.

Contract: docs/contracts/canonical.md (v1.2).

Design choices:
1. ``clean_column`` always produces one of four dtypes ("boolean", "Int64",
   "float64", "string"), so every later step only has to handle four cases,
   not every dtype pandas or a file format can produce.
2. A float value narrower than 64 bits (float16, float32, Float32) is
   converted through its *own* shortest text form before widening to
   float64, so float32 0.1 becomes float64 0.1 and float16 0.1 becomes
   float64 0.1, instead of the narrow dtype's exact (longer) stored value.
   Widening through a different narrow dtype first (e.g. float16 through
   float32) would give the wrong shortest form, so each narrow dtype takes
   its own text.
3. An ``object`` column is treated as boolean input when every non-missing
   value is a Python ``bool`` or numpy ``bool_`` (this is what Parquet
   delivers for a true/false column with missing values), so a parent and
   a column-dropped child don't disagree on a column's kind just because
   one of them has a missing value.
4. ``canonicalize`` never modifies the input frame: every column is read
   into a fresh array or Series before any cleaning happens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from datasetdna.canonical.types import (
    MAX_CATEGORIES,
    NUMBER_PATTERN,
    ColumnInfo,
    ColumnKind,
    decimal_places,
    infer_kind,
    normalize_name,
    normalize_text,
)

_NUMBER_RE = re.compile(NUMBER_PATTERN)

# Narrow float dtypes, each mapped to the numpy scalar type whose own
# shortest text form must be taken (never widen to a different narrow dtype
# first: float16 through float32 gives the wrong shortest form).
_NARROW_FLOAT_SCALAR: dict[str, type[np.floating[Any]]] = {
    "float16": np.float16,
    "float32": np.float32,
    "Float32": np.float32,
}


def _is_object_boolean_column(values: pd.Series) -> bool:
    """Whether an ``object`` column's non-missing values are all booleans."""
    if not pd.api.types.is_object_dtype(values.dtype):
        return False
    non_missing = [v for v in values if not pd.isna(v)]
    if not non_missing:
        return False
    return all(isinstance(v, (bool, np.bool_)) for v in non_missing)


def _finalize_numeric(arr: np.ndarray, index: pd.Index) -> pd.Series:
    finite = np.isfinite(arr)
    arr = np.where(finite, arr, np.nan)
    is_zero = finite & (arr == 0.0)
    arr = np.where(is_zero, 0.0, arr)

    non_missing = arr[~np.isnan(arr)]
    if len(non_missing) == 0:
        return pd.Series(arr, index=index, dtype="float64")

    whole = bool(
        np.all(non_missing == np.trunc(non_missing)) and np.all(np.abs(non_missing) < 2**53)
    )
    if not whole:
        return pd.Series(arr, index=index, dtype="float64")

    missing = np.isnan(arr)
    int_values = np.where(missing, 0, arr).astype(np.int64)
    out = pd.Series(int_values, index=index, dtype="Int64")
    return out.mask(missing)


def _clean_numeric(values: pd.Series) -> pd.Series:
    narrow_scalar = _NARROW_FLOAT_SCALAR.get(str(values.dtype))

    def to_float(value: Any) -> float:
        if pd.isna(value):
            return float("nan")
        if narrow_scalar is not None:
            return float(str(narrow_scalar(value)))
        return float(value)

    arr = np.array([to_float(v) for v in values], dtype=np.float64)
    return _finalize_numeric(arr, values.index)


def _clean_text_or_object(values: pd.Series) -> pd.Series:
    normalized: list[str | None] = []
    for value in values:
        if pd.isna(value):
            normalized.append(None)
        else:
            normalized.append(normalize_text(str(value)))

    remaining = [n for n in normalized if n is not None]
    if remaining and all(_NUMBER_RE.fullmatch(n) for n in remaining):
        arr = np.array(
            [float("nan") if n is None else float(n) for n in normalized],
            dtype=np.float64,
        )
        return _finalize_numeric(arr, values.index)

    text_array = pd.array(normalized, dtype="string")
    return pd.Series(text_array, index=values.index)


def clean_column(values: pd.Series) -> pd.Series:
    """Clean one column into "boolean", "Int64", "float64" or "string" dtype."""
    dtype = values.dtype
    if pd.api.types.is_bool_dtype(dtype) or _is_object_boolean_column(values):
        return values.astype("boolean")
    if pd.api.types.is_numeric_dtype(dtype):
        return _clean_numeric(values)
    return _clean_text_or_object(values)


@dataclass(frozen=True)
class CanonicalTable:
    """The canonical form of one table, plus a description of every column."""

    data: pd.DataFrame
    columns: tuple[ColumnInfo, ...]
    n_rows: int


def _recast_for_output(cleaned: pd.Series, kind: ColumnKind) -> pd.Series:
    if kind == ColumnKind.BOOLEAN and str(cleaned.dtype) != "boolean":
        return cleaned.astype("boolean")
    return cleaned


def canonicalize(df: pd.DataFrame, *, max_categories: int = MAX_CATEGORIES) -> CanonicalTable:
    """Turn ``df`` into one standard form, plus a description of every column."""
    normalized_names = [normalize_name(c) for c in df.columns]
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError("input columns must have distinct normalized names")

    n_rows = len(df)
    kept: dict[str, pd.Series] = {}
    kept_names: list[str] = []
    infos: list[ColumnInfo] = []

    for orig_name, norm_name in zip(df.columns, normalized_names, strict=True):
        cleaned = clean_column(df[orig_name])
        kind = infer_kind(cleaned, norm_name, max_categories=max_categories)

        n_missing = int(cleaned.isna().sum())
        non_missing = cleaned[cleaned.notna()]
        n_distinct = int(non_missing.nunique())

        decimals: int | None = None
        if kind == ColumnKind.NUMERIC:
            decimals = decimal_places(non_missing.to_numpy(dtype="float64"))

        if kind == ColumnKind.BOOLEAN:
            low_cardinality = True
        elif kind in (ColumnKind.NUMERIC, ColumnKind.CATEGORICAL):
            low_cardinality = n_distinct <= max_categories
        else:
            low_cardinality = False

        info = ColumnInfo(
            name=norm_name,
            kind=kind,
            n_missing=n_missing,
            n_distinct=n_distinct,
            decimals=decimals,
            low_cardinality=low_cardinality,
        )
        infos.append(info)
        if info.kept:
            kept_names.append(norm_name)
            kept[norm_name] = _recast_for_output(cleaned, kind)

    if kept_names:
        data = pd.DataFrame(kept, columns=kept_names)
        data.index = pd.RangeIndex(n_rows)
    else:
        data = pd.DataFrame(index=pd.RangeIndex(n_rows))

    return CanonicalTable(data=data, columns=tuple(infos), n_rows=n_rows)
