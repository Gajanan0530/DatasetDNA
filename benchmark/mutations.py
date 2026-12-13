"""Seeded, labelled table mutations for the DatasetDNA benchmark.

Each function in this module takes a parent table and a seeded
``numpy.random.Generator`` and returns a :class:`MutationResult`: a child
table plus the exact ground truth of what changed (taxonomy label, the
parameters used, and where every child row and column came from).

Contract: docs/contracts/mutations.md
Tests:    tests/unit/test_mutations.py, tests/property/test_mutations_props.py

Design choices made in this draft (flagged in the contract as the owner's
to decide — logged here so they're easy to revisit):

1. Row/column maps are carried along as each function runs, rather than
   recomputed afterwards by comparing child to parent.
2. Common checks (empty table, missing column, wrong type) are small
   shared helpers (``_require_*``) rather than inlined in every function.
3. ``compose`` chains row maps with ``previous_map[current_map]`` — the
   new row map's value at position i is "which row of the *original*
   input the mutation chain's i-th output row came from". Column lineage
   is chained the same way: a step's own lineage (relative to its input)
   is looked up against the lineage already built up so far.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class Label(StrEnum):
    EXACT_COPY = "EXACT_COPY"
    ROW_SUBSET = "ROW_SUBSET"
    COLUMN_SUBSET = "COLUMN_SUBSET"
    MERGE = "MERGE"
    RECODE = "RECODE"
    NUMERIC_TRANSFORM = "NUMERIC_TRANSFORM"
    TARGET_CHANGE = "TARGET_CHANGE"
    NOISE = "NOISE"


@dataclass(frozen=True)
class Transform:
    kind: str
    params: Mapping[str, Any]


@dataclass(frozen=True)
class ColumnLineage:
    source: str | None
    transforms: tuple[Transform, ...]


@dataclass(frozen=True)
class Step:
    name: str
    params: Mapping[str, Any]


@dataclass(frozen=True)
class MutationResult:
    child: pd.DataFrame
    labels: frozenset[Label]
    steps: tuple[Step, ...]
    row_map: np.ndarray
    row_parent: np.ndarray
    col_map: Mapping[str, ColumnLineage]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _require_nonempty(df: pd.DataFrame) -> None:
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("input table must have at least one row and one column")


def _require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise KeyError(f"column {column!r} not found")


def _require_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    series = df[column]
    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(f"column {column!r} must be numeric")
    return series


def _require_categorical(df: pd.DataFrame, column: str) -> pd.Series:
    # Only float columns are refused. Many source tables store categories
    # as integer codes (e.g. 1 = male, 2 = female), so integer and boolean
    # columns are accepted here.
    series = df[column]
    if pd.api.types.is_float_dtype(series):
        raise TypeError(f"column {column!r} must be categorical, not a float column")
    return series


def _rename_to_fresh_labels(
    categories: np.ndarray, rng: np.random.Generator, *, prefix: str
) -> dict[Any, str]:
    """Build a random bijection from `categories` to brand-new label strings.

    Never maps a category to itself or to another existing category value,
    so the result can never accidentally come out as an exact copy (which
    a same-set shuffle can, and did: with 2 classes a coin-flip of
    `{a, b} -> {a, b}` leaves things unchanged about half the time).
    """
    k = len(categories)
    existing = set(categories.tolist())
    while any(f"{prefix}{i}" in existing for i in range(k)):
        prefix = f"_{prefix}"
    new_labels = [f"{prefix}{i}" for i in range(k)]
    order = rng.permutation(k)
    return {cat: new_labels[order[i]] for i, cat in enumerate(categories)}


def _require_min_rows(df: pd.DataFrame, minimum: int) -> None:
    if len(df) < minimum:
        raise ValueError(f"need at least {minimum} rows, got {len(df)}")


def _require_some_non_missing(values: np.ndarray, column: str) -> None:
    if np.isnan(values).all():
        raise ValueError(f"column {column!r} has no non-missing values")


def _integer_dtype_range(dtype: Any) -> tuple[int, int]:
    """The (min, max) an integer dtype can hold, nullable or not.

    Pandas' nullable integer dtypes (``Int8``, ``UInt8``, ...) expose the
    underlying numpy dtype via ``.numpy_dtype``; a plain numpy dtype
    (``int8``, ...) is already what ``np.iinfo`` wants directly.
    """
    numpy_dtype = dtype.numpy_dtype if pd.api.types.is_extension_array_dtype(dtype) else dtype
    info = np.iinfo(numpy_dtype)
    return int(info.min), int(info.max)


def _identity_col_map(df: pd.DataFrame) -> dict[str, ColumnLineage]:
    return {col: ColumnLineage(source=col, transforms=()) for col in df.columns}


def _default_row_map(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64)


def _zeros_row_parent(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.int64)


def _decimal_places(step: float) -> int:
    """How many decimal places `step` itself has, e.g. 0.1 -> 1, 1000 -> 0.

    Works off the string form of the float (not raw division/float-math),
    so it isn't thrown off by binary floating-point representation.
    """
    text = repr(float(step))
    if "e" in text or "E" in text:
        mantissa, exponent_str = text.lower().split("e")
        exponent = int(exponent_str)
        mantissa_decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        return max(0, mantissa_decimals - exponent)
    if "." not in text:
        return 0
    return len(text.split(".")[1].rstrip("0"))


def _round_half_away_from_zero(values: np.ndarray, step: float) -> np.ndarray:
    scaled = values / step
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    result = rounded * step
    # `result` should already be an exact multiple of `step`, but binary
    # floating point can leave a tiny tail (3 * 0.1 == 0.30000000000000004).
    # Snap to the number of decimal places `step` itself has, so a column
    # rounded to 0.1 reads back as "1 decimal place", not "17 decimals" —
    # Phase 2's precision detection depends on that.
    return np.round(result, _decimal_places(step))


# ---------------------------------------------------------------------------
# Unary mutations
# ---------------------------------------------------------------------------


def shuffle(df: pd.DataFrame, rng: np.random.Generator) -> MutationResult:
    _require_nonempty(df)
    n = len(df)
    row_order = rng.permutation(n)
    col_order = rng.permutation(np.asarray(df.columns, dtype=object))
    child = df.iloc[row_order][list(col_order)].reset_index(drop=True)

    return MutationResult(
        child=child,
        labels=frozenset({Label.EXACT_COPY}),
        steps=(Step(name="shuffle", params={}),),
        row_map=row_order.astype(np.int64),
        row_parent=_zeros_row_parent(n),
        col_map=_identity_col_map(child),
    )


def sample_rows(df: pd.DataFrame, rng: np.random.Generator, *, frac: float) -> MutationResult:
    _require_nonempty(df)
    if not (0 < frac < 1):
        raise ValueError("frac must be in (0, 1)")
    _require_min_rows(df, 2)

    n = len(df)
    k = max(1, int(np.floor(frac * n)))
    if k >= n:
        raise ValueError("sample_rows must return strictly fewer rows than the parent")

    chosen = np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)
    child = df.iloc[chosen].reset_index(drop=True)

    return MutationResult(
        child=child,
        labels=frozenset({Label.ROW_SUBSET}),
        steps=(Step(name="sample_rows", params={"frac": frac}),),
        row_map=chosen,
        row_parent=_zeros_row_parent(k),
        col_map=_identity_col_map(child),
    )


def filter_rows(
    df: pd.DataFrame, rng: np.random.Generator, *, column: str, keep_frac: float
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    if not (0 < keep_frac < 1):
        raise ValueError("keep_frac must be in (0, 1)")
    _require_min_rows(df, 2)

    series = df[column]
    non_missing = series.notna()

    if pd.api.types.is_numeric_dtype(series):
        values = series[non_missing]
        if values.empty:
            raise ValueError("column has no non-missing values")
        threshold = values.quantile(keep_frac, interpolation="lower")
        keep_mask = non_missing & (series <= threshold)
    else:
        categories = series[non_missing].unique()
        k_cat = len(categories)
        if k_cat < 2:
            raise ValueError("column must have at least 2 categories")
        n_keep = max(1, int(np.floor(keep_frac * k_cat)))
        kept_categories = rng.choice(categories, size=n_keep, replace=False)
        keep_mask = non_missing & series.isin(kept_categories)

    chosen = np.flatnonzero(keep_mask.to_numpy()).astype(np.int64)
    if chosen.shape[0] == 0 or chosen.shape[0] >= len(df):
        raise ValueError("filter_rows must return a nonempty, proper subset")

    child = df.iloc[chosen].reset_index(drop=True)

    return MutationResult(
        child=child,
        labels=frozenset({Label.ROW_SUBSET}),
        steps=(Step(name="filter_rows", params={"column": column, "keep_frac": keep_frac}),),
        row_map=chosen,
        row_parent=_zeros_row_parent(chosen.shape[0]),
        col_map=_identity_col_map(child),
    )


def drop_columns(
    df: pd.DataFrame, rng: np.random.Generator, *, columns: Sequence[str]
) -> MutationResult:
    _require_nonempty(df)
    columns = list(columns)
    if len(columns) == 0:
        raise ValueError("must drop at least one column")
    for c in columns:
        _require_column(df, c)

    drop_set = set(columns)
    remaining = [c for c in df.columns if c not in drop_set]
    if len(remaining) == 0:
        raise ValueError("must keep at least one column")

    n = len(df)
    child = df[remaining].reset_index(drop=True)

    return MutationResult(
        child=child,
        labels=frozenset({Label.COLUMN_SUBSET}),
        steps=(Step(name="drop_columns", params={"columns": columns}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=_identity_col_map(child),
    )


def add_id_column(
    df: pd.DataFrame, rng: np.random.Generator, *, name: str = "row_id"
) -> MutationResult:
    _require_nonempty(df)
    if name in df.columns:
        raise ValueError(f"column {name!r} already exists")

    n = len(df)
    ids: set[int] = set()
    while len(ids) < n:
        draw = rng.integers(0, np.iinfo(np.int64).max, size=n - len(ids), dtype=np.int64)
        ids.update(int(v) for v in draw)
    id_array = np.array(sorted(ids), dtype=np.int64)
    rng.shuffle(id_array)

    child = df.reset_index(drop=True).copy()
    child[name] = id_array

    col_map = _identity_col_map(df.reset_index(drop=True))
    col_map[name] = ColumnLineage(source=None, transforms=(Transform(kind="new", params={}),))

    return MutationResult(
        child=child,
        labels=frozenset({Label.EXACT_COPY}),
        steps=(Step(name="add_id_column", params={"name": name}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def round_numeric(
    df: pd.DataFrame, rng: np.random.Generator, *, column: str, step: float
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_numeric(df, column)
    if not (step > 0):
        raise ValueError("step must be > 0")

    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    _require_some_non_missing(values, column)
    rounded = _round_half_away_from_zero(values, step)
    na_mask = np.isnan(values)

    is_int_input = pd.api.types.is_integer_dtype(series.dtype)
    is_whole_step = float(step).is_integer()

    out: np.ndarray | pd.Series
    if is_int_input and is_whole_step:
        # Build the values first, as plain int64 (standing in 0 for the
        # missing positions, which get overwritten with NA right after).
        safe = np.where(na_mask, 0, rounded).astype(np.int64)
        non_missing_vals = safe[~na_mask]

        # A rounded value can fall outside what a small integer type
        # (int8, uint8, ...) can hold — e.g. 125 rounded to the nearest
        # 10 is 130, which doesn't fit in int8. If that happens, widen
        # rather than crash: Int64 for a nullable column (keeps it able
        # to hold missing values), plain int64 otherwise. A column that
        # still fits keeps its original dtype, unchanged.
        is_nullable = pd.api.types.is_extension_array_dtype(series.dtype)
        lo, hi = _integer_dtype_range(series.dtype)
        fits = bool(non_missing_vals.min() >= lo and non_missing_vals.max() <= hi)
        target_dtype = series.dtype if fits else ("Int64" if is_nullable else np.int64)

        # Hand the values to the target dtype via Series(..., dtype=...)
        # rather than pd.array(..., dtype=...) — pandas' type stubs for
        # the latter only accept a narrow, fixed list of dtypes and
        # reject an arbitrary `target_dtype` under strict mypy.
        out = pd.Series(safe, dtype=target_dtype)
        if na_mask.any():
            out = out.mask(na_mask, other=pd.NA)
    else:
        out = rounded

    child = df.reset_index(drop=True).copy()
    child[column] = out

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column, transforms=(Transform(kind="round", params={"step": step}),)
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.NUMERIC_TRANSFORM}),
        steps=(Step(name="round_numeric", params={"column": column, "step": step}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def scale_numeric(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    column: str,
    factor: float,
    offset: float = 0.0,
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_numeric(df, column)
    if factor == 0:
        raise ValueError("factor must not be 0")

    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    _require_some_non_missing(values, column)

    child = df.reset_index(drop=True).copy()
    child[column] = values * factor + offset

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column,
        transforms=(Transform(kind="scale", params={"factor": factor, "offset": offset}),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.NUMERIC_TRANSFORM}),
        steps=(
            Step(
                name="scale_numeric",
                params={"column": column, "factor": factor, "offset": offset},
            ),
        ),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def standardize(df: pd.DataFrame, rng: np.random.Generator, *, column: str) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_numeric(df, column)

    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    _require_some_non_missing(values, column)
    mean = np.nanmean(values)
    std = np.nanstd(values, ddof=0)
    if std == 0:
        raise ValueError("column has zero standard deviation")

    child = df.reset_index(drop=True).copy()
    child[column] = (values - mean) / std

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column, transforms=(Transform(kind="standardize", params={}),)
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.NUMERIC_TRANSFORM}),
        steps=(Step(name="standardize", params={"column": column}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def bin_numeric(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    column: str,
    n_bins: int,
    strategy: str,
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_numeric(df, column)
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if strategy not in ("uniform", "quantile"):
        raise ValueError("strategy must be 'uniform' or 'quantile'")

    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    _require_some_non_missing(values, column)
    na_mask = np.isnan(values)
    non_missing = values[~na_mask]
    if non_missing.min() == non_missing.max():
        raise ValueError("column is constant and cannot be binned")

    if strategy == "uniform":
        edges = np.linspace(non_missing.min(), non_missing.max(), n_bins + 1)
    else:
        edges = np.quantile(non_missing, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)

    codes_non_missing = np.clip(
        np.digitize(non_missing, edges[1:-1], right=True), 0, len(edges) - 2
    )

    codes = pd.Series(np.nan, index=range(len(values)), dtype="float64")
    codes.loc[~na_mask] = codes_non_missing
    out = codes.astype("Int64")

    child = df.reset_index(drop=True).copy()
    child[column] = out

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column,
        transforms=(Transform(kind="bin", params={"n_bins": n_bins, "strategy": strategy}),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.NUMERIC_TRANSFORM}),
        steps=(
            Step(
                name="bin_numeric",
                params={"column": column, "n_bins": n_bins, "strategy": strategy},
            ),
        ),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def recode_categories(df: pd.DataFrame, rng: np.random.Generator, *, column: str) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_categorical(df, column)

    categories = np.asarray(series.dropna().unique(), dtype=object)
    if len(categories) == 0:
        raise ValueError("column has no non-missing categories")

    # New names must not appear in the parent column (per contract): plain
    # "renaming" the categories among themselves could leave some, or all,
    # of them mapped to themselves by chance, which would be an EXACT_COPY
    # mislabelled as RECODE. Generate fresh names instead, e.g. cat_0 ..
    # cat_{k-1}.
    mapping = _rename_to_fresh_labels(categories, rng, prefix="cat_")

    recoded = series.reset_index(drop=True).map(mapping).astype("string")

    child = df.reset_index(drop=True).copy()
    child[column] = recoded

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column,
        transforms=(Transform(kind="recode", params={"mapping": mapping}),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.RECODE}),
        steps=(Step(name="recode_categories", params={"column": column}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def integer_encode(
    df: pd.DataFrame, rng: np.random.Generator, *, column: str, order: str
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_categorical(df, column)
    if order not in ("sorted", "random"):
        raise ValueError("order must be 'sorted' or 'random'")

    categories = np.asarray(series.dropna().unique(), dtype=object)
    if len(categories) == 0:
        raise ValueError("column has no non-missing categories")
    if order == "sorted":
        ordered = np.sort(categories)
    else:
        ordered = categories.copy()
        rng.shuffle(ordered)
    mapping = {cat: code for code, cat in enumerate(ordered)}

    codes = series.reset_index(drop=True).map(mapping).astype("Int64")

    child = df.reset_index(drop=True).copy()
    child[column] = codes

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column,
        transforms=(Transform(kind="integer_encode", params={"order": order, "mapping": mapping}),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.RECODE}),
        steps=(Step(name="integer_encode", params={"column": column, "order": order}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def one_hot(df: pd.DataFrame, rng: np.random.Generator, *, column: str) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_categorical(df, column)

    categories = series.dropna().unique()
    if len(categories) == 0:
        raise ValueError("column has no non-missing categories")
    new_names = [f"{column}__{j}" for j in range(len(categories))]
    for name in new_names:
        if name in df.columns:
            raise ValueError(f"column {name!r} already exists")

    kept_columns = [c for c in df.columns if c != column]
    series_reset = series.reset_index(drop=True)

    child = df[kept_columns].reset_index(drop=True)
    for name, cat in zip(new_names, categories, strict=True):
        # A missing row compares to <NA> (nullable-string dtypes), not False,
        # so it must be forced to False explicitly before casting to int64 —
        # the contract wants a missing row to come out as all zeros.
        child[name] = (series_reset == cat).fillna(False).astype(np.int64)

    n = len(df)
    col_map: dict[str, ColumnLineage] = {
        c: ColumnLineage(source=c, transforms=()) for c in kept_columns
    }
    for name, cat in zip(new_names, categories, strict=True):
        col_map[name] = ColumnLineage(
            source=column,
            transforms=(Transform(kind="one_hot", params={"category": cat}),),
        )

    return MutationResult(
        child=child,
        labels=frozenset({Label.RECODE}),
        steps=(Step(name="one_hot", params={"column": column}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def change_target(
    df: pd.DataFrame, rng: np.random.Generator, *, target: str, mode: str
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, target)
    if mode not in ("relabel", "binarize", "merge"):
        raise ValueError("mode must be 'relabel', 'binarize' or 'merge'")

    series = df[target]
    if series.isna().any():
        raise ValueError("target column must not contain missing values")

    classes = series.unique()
    k = len(classes)
    target_reset = series.reset_index(drop=True)
    child = df.reset_index(drop=True).copy()

    if mode == "relabel":
        if k < 2:
            raise ValueError("relabel needs at least 2 classes")
        # Same fix as recode_categories: a same-set shuffle of class names
        # can land on (or very close to) the identity mapping by chance —
        # confirmed at 91/200 seeds for 2 classes — which would label an
        # unchanged target as TARGET_CHANGE. Fresh names instead.
        mapping = _rename_to_fresh_labels(np.asarray(classes, dtype=object), rng, prefix="cls_")
        child[target] = target_reset.map(mapping).astype("string")
        transform_params: dict[str, Any] = {"mode": mode, "mapping": mapping}

    elif mode == "binarize":
        if k < 2:
            raise ValueError("binarize needs at least 2 classes")
        positive = rng.choice(classes)
        child[target] = (target_reset == positive).astype(np.int64)
        transform_params = {"mode": mode, "positive": positive}

    else:  # merge
        if k < 3:
            raise ValueError("merge needs at least 3 classes")
        chosen = rng.choice(classes, size=2, replace=False)
        absorbed, survivor = chosen[0], chosen[1]
        child[target] = target_reset.replace({absorbed: survivor}).astype(series.dtype)
        transform_params = {"mode": mode, "merged_into": survivor, "absorbed": absorbed}

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[target] = ColumnLineage(
        source=target,
        transforms=(Transform(kind="target_change", params=transform_params),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.TARGET_CHANGE}),
        steps=(Step(name="change_target", params={"target": target, "mode": mode}),),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


def add_gaussian_noise(
    df: pd.DataFrame, rng: np.random.Generator, *, column: str, rel_scale: float
) -> MutationResult:
    _require_nonempty(df)
    _require_column(df, column)
    series = _require_numeric(df, column)
    if not (rel_scale > 0):
        raise ValueError("rel_scale must be > 0")

    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    _require_some_non_missing(values, column)
    na_mask = np.isnan(values)
    std = np.nanstd(values, ddof=0)
    if std == 0:
        raise ValueError("column has zero standard deviation")

    noise = rng.normal(loc=0.0, scale=rel_scale * std, size=values.shape)
    noisy = values + noise
    noisy[na_mask] = np.nan

    child = df.reset_index(drop=True).copy()
    child[column] = noisy

    n = len(df)
    col_map = _identity_col_map(child)
    col_map[column] = ColumnLineage(
        source=column,
        transforms=(Transform(kind="noise", params={"rel_scale": rel_scale}),),
    )

    return MutationResult(
        child=child,
        labels=frozenset({Label.NOISE}),
        steps=(
            Step(
                name="add_gaussian_noise",
                params={"column": column, "rel_scale": rel_scale},
            ),
        ),
        row_map=_default_row_map(n),
        row_parent=_zeros_row_parent(n),
        col_map=col_map,
    )


# ---------------------------------------------------------------------------
# Multi-table / multi-step functions
# ---------------------------------------------------------------------------


def split_rows(
    df: pd.DataFrame, rng: np.random.Generator, *, test_frac: float
) -> tuple[MutationResult, MutationResult]:
    _require_nonempty(df)
    if not (0 < test_frac < 1):
        raise ValueError("test_frac must be in (0, 1)")
    _require_min_rows(df, 2)

    n = len(df)
    n_test = max(1, int(np.floor(test_frac * n)))
    n_train = n - n_test
    if n_train < 1 or n_test < 1:
        raise ValueError("both splits must be non-empty")

    permuted = rng.permutation(n)
    test_idx = np.sort(permuted[:n_test]).astype(np.int64)
    train_idx = np.sort(permuted[n_test:]).astype(np.int64)

    def _build(idx: np.ndarray) -> MutationResult:
        child = df.iloc[idx].reset_index(drop=True)
        return MutationResult(
            child=child,
            labels=frozenset({Label.ROW_SUBSET}),
            steps=(Step(name="split_rows", params={"test_frac": test_frac}),),
            row_map=idx,
            row_parent=_zeros_row_parent(len(idx)),
            col_map=_identity_col_map(child),
        )

    return _build(train_idx), _build(test_idx)


def concat_rows(
    parents: Sequence[pd.DataFrame], rng: np.random.Generator, *, shuffle: bool = True
) -> MutationResult:
    if len(parents) < 2:
        raise ValueError("concat_rows needs at least 2 parents")

    first_cols = list(parents[0].columns)
    first_col_set = set(first_cols)
    for p in parents:
        _require_nonempty(p)
        if set(p.columns) != first_col_set:
            raise ValueError("all parents must have the same set of column names")

    frames = []
    row_parent_parts = []
    row_map_parts = []
    for parent_idx, p in enumerate(parents):
        aligned = p[first_cols].reset_index(drop=True)
        frames.append(aligned)
        row_parent_parts.append(np.full(len(aligned), parent_idx, dtype=np.int64))
        row_map_parts.append(np.arange(len(aligned), dtype=np.int64))

    combined = pd.concat(frames, ignore_index=True)
    row_parent = np.concatenate(row_parent_parts)
    row_map = np.concatenate(row_map_parts)

    if shuffle:
        order = rng.permutation(len(combined))
        combined = combined.iloc[order].reset_index(drop=True)
        row_parent = row_parent[order]
        row_map = row_map[order]

    col_map = {col: ColumnLineage(source=col, transforms=()) for col in combined.columns}

    return MutationResult(
        child=combined,
        labels=frozenset({Label.MERGE}),
        steps=(Step(name="concat_rows", params={"shuffle": shuffle}),),
        row_map=row_map,
        row_parent=row_parent,
        col_map=col_map,
    )


def compose(
    df: pd.DataFrame,
    rng: np.random.Generator,
    steps: Sequence[tuple[Callable[..., MutationResult], Mapping[str, Any]]],
) -> MutationResult:
    steps = list(steps)
    if len(steps) == 0:
        raise ValueError("steps must not be empty")

    current_df = df
    current_row_map = _default_row_map(len(df))
    current_col_map: Mapping[str, ColumnLineage] = _identity_col_map(df)
    all_labels: set[Label] = set()
    all_steps: list[Step] = []

    for func, kwargs in steps:
        result = func(current_df, rng, **kwargs)

        # previous_map[current_map]: current_map[i] is a position in
        # current_df; previous_map maps that position back to the
        # original df, so previous_map[current_map] gives, for each
        # new child row, its position in the original df.
        new_row_map = current_row_map[result.row_map]

        new_col_map: dict[str, ColumnLineage] = {}
        for col, lineage in result.col_map.items():
            if lineage.source is None:
                new_col_map[col] = lineage
            else:
                prior = current_col_map[lineage.source]
                new_col_map[col] = ColumnLineage(
                    source=prior.source,
                    transforms=prior.transforms + lineage.transforms,
                )

        all_labels.update(result.labels)
        all_steps.extend(result.steps)

        current_df = result.child
        current_row_map = new_row_map
        current_col_map = new_col_map

    if len(all_labels) > 1:
        all_labels.discard(Label.EXACT_COPY)

    return MutationResult(
        child=current_df,
        labels=frozenset(all_labels),
        steps=tuple(all_steps),
        row_map=current_row_map,
        row_parent=_zeros_row_parent(len(current_df)),
        col_map=current_col_map,
    )
