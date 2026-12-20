"""Types and column-kind inference for the canonicalizer.

Contract: docs/contracts/canonical.md (v1.0).

Design choices:
1. Kind inference looks at every non-missing value (not a sample), so the
   answer cannot change when rows are shuffled.
2. ``looks_like_id_name`` splits a column name into lowercase tokens at
   non-alphanumeric characters, camelCase boundaries, and letter/digit
   boundaries, then checks only the last token (or the special
   ``["unnamed", "0"]`` case). This keeps a real column like ``income``
   from being treated as an ID just because every value happens to be
   unique.
3. ``decimal_places`` searches decimal counts from 0 upward and accepts the
   first one within a small relative tolerance, so float noise like
   ``0.1 + 0.2`` does not force the maximum decimal count.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

MAX_CATEGORIES = 50
MAX_DECIMALS = 10

MISSING_TOKENS = frozenset({"", "?", "na", "n/a", "nan", "null", "none"})
ID_NAME_TOKENS = frozenset({"id", "uuid", "idx", "index", "key"})

# Text that counts as a number: an optional sign, a mantissa with at least
# one digit before or after the decimal point, and an optional exponent.
NUMBER_PATTERN = r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])")
_ALNUM_BOUNDARY = re.compile(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")
_NON_ALNUM_RUN = re.compile(r"[^0-9A-Za-z]+")
_WHITESPACE_RUN = re.compile(r"\s+")


class ColumnKind(StrEnum):
    """What kind of data a column holds, after cleaning."""

    NUMERIC = "NUMERIC"
    CATEGORICAL = "CATEGORICAL"
    TEXT = "TEXT"
    BOOLEAN = "BOOLEAN"
    ID = "ID"
    CONSTANT = "CONSTANT"
    EMPTY = "EMPTY"


DROPPED_KINDS = frozenset({ColumnKind.ID, ColumnKind.CONSTANT, ColumnKind.EMPTY})


@dataclass(frozen=True)
class ColumnInfo:
    """A description of one input column, computed after cleaning."""

    name: str
    kind: ColumnKind
    n_missing: int
    n_distinct: int
    decimals: int | None
    low_cardinality: bool

    @property
    def kept(self) -> bool:
        return self.kind not in DROPPED_KINDS


def normalize_text(value: str) -> str | None:
    """Normalize one text value, or return None if it means "missing"."""
    text = unicodedata.normalize("NFC", value)
    text = text.strip()
    text = _WHITESPACE_RUN.sub(" ", text)
    if text.lower() in MISSING_TOKENS:
        return None
    return text


def normalize_name(name: object) -> str:
    """Normalize a column name. Never returns None; an empty name is ""."""
    text = unicodedata.normalize("NFC", str(name))
    text = text.strip()
    return _WHITESPACE_RUN.sub(" ", text)


def looks_like_id_name(name: str) -> bool:
    """Whether a (normalized) column name looks like it names an ID."""
    spaced = _CAMEL_BOUNDARY.sub(" ", name)
    spaced = _ALNUM_BOUNDARY.sub(" ", spaced)
    tokens = [tok.lower() for tok in _NON_ALNUM_RUN.split(spaced) if tok]
    if not tokens:
        return False
    if tokens[-1] in ID_NAME_TOKENS:
        return True
    return tokens == ["unnamed", "0"]


def decimal_places(values: np.ndarray, max_decimals: int = MAX_DECIMALS) -> int:
    """The smallest number of decimal places that round-trips every value."""
    if values.size == 0:
        return 0
    tolerance = 1e-12 * np.maximum(1.0, np.abs(values))
    for d in range(max_decimals + 1):
        rounded = np.round(values, d)
        if np.all(np.abs(rounded - values) <= tolerance):
            return d
    return max_decimals


def infer_kind(
    values: pd.Series, name: str, *, max_categories: int = MAX_CATEGORIES
) -> ColumnKind:
    """Decide a cleaned column's kind. ``values`` must already be cleaned."""
    non_missing = values[values.notna()]
    if len(non_missing) == 0:
        return ColumnKind.EMPTY

    distinct = non_missing.unique()
    n_distinct = len(distinct)
    if n_distinct == 1:
        return ColumnKind.CONSTANT

    dtype_str = str(values.dtype)

    if dtype_str == "boolean":
        return ColumnKind.BOOLEAN
    if dtype_str == "Int64" and set(non_missing.tolist()) <= {0, 1}:
        return ColumnKind.BOOLEAN

    n_missing = int(values.isna().sum())
    all_distinct = n_distinct == len(values)
    if n_missing == 0 and all_distinct and dtype_str in ("Int64", "string"):
        if looks_like_id_name(name):
            return ColumnKind.ID
        if dtype_str == "Int64" and len(values) >= 20:
            int_values = non_missing.to_numpy(dtype=np.int64)
            lo, hi = int(int_values.min()), int(int_values.max())
            if hi - lo + 1 == len(int_values):
                return ColumnKind.ID

    if dtype_str in ("Int64", "float64"):
        return ColumnKind.NUMERIC
    if dtype_str == "string" and n_distinct <= max_categories:
        return ColumnKind.CATEGORICAL
    return ColumnKind.TEXT
