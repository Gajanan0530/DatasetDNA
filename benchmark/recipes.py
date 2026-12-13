"""Pair recipes: how to rebuild every benchmark table from a public base table and a seed.

Manifests store recipes, never data. ``materialize`` replays a recipe through the owner's
``benchmark.mutations`` and returns the exact same table every time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from benchmark import mutations as m

EdgeType = Literal["PARENT_OF", "SIBLING", "UNRELATED"]
FalseFriendMethod = Literal["normal-v1", "quantile-v2"]
PairKind = Literal["parent_child", "grandparent", "sibling", "unrelated", "false_friend", "merge"]


class StepSpec(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SplitPart(BaseModel):
    """Take one side of ``split_rows`` on the root table (used to build MERGE parents)."""

    test_frac: float
    part: Literal["train", "test"]
    seed: int


class TableRef(BaseModel):
    """A recipe for one table: base -> optional split part -> mutation steps."""

    base_id: str
    root_steps: list[StepSpec] = Field(default_factory=list)  # e.g. size cap; part of the root
    root_seed: int
    split: SplitPart | None = None
    steps: list[StepSpec] = Field(default_factory=list)
    seed: int = 0
    false_friend: bool = False  # independently generated values with the base's schema
    # How false-friend values are drawn. "normal-v1" is what benchmark v1 used (kept so v1
    # replays exactly); "quantile-v2" follows each column's real distribution (D-022).
    false_friend_method: FalseFriendMethod = "normal-v1"
    merge_of: list[TableRef] | None = None  # MERGE child: concat of these tables

    def key(self) -> str:
        """Stable content key, used for ids and caching."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


class PairRecipe(BaseModel):
    pair_id: str
    kind: PairKind
    edge: EdgeType
    a: TableRef  # the parent when edge == PARENT_OF
    b: TableRef  # the child when edge == PARENT_OF
    labels: list[str] = Field(default_factory=list)
    family_ids: list[str]
    split: str = ""


BaseLoader = Callable[[str], pd.DataFrame]


def stable_int(*parts: object) -> int:
    """Deterministic 63-bit integer from any parts (no Python hash randomization)."""
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


def _apply(df: pd.DataFrame, steps: list[StepSpec], seed: int) -> pd.DataFrame:
    if not steps:
        return df
    fns = [(getattr(m, s.name), s.params) for s in steps]
    result: pd.DataFrame = m.compose(df, np.random.default_rng(seed), fns).child
    return result


def materialize_root(ref: TableRef, load_base: BaseLoader) -> pd.DataFrame:
    return _apply(load_base(ref.base_id), ref.root_steps, ref.root_seed)


def materialize(ref: TableRef, load_base: BaseLoader) -> pd.DataFrame:
    """Rebuild the table a recipe describes. Same recipe, same table."""
    if ref.merge_of is not None:
        parents = [materialize(p, load_base) for p in ref.merge_of]
        merged: pd.DataFrame = m.concat_rows(parents, np.random.default_rng(ref.seed)).child
        return merged
    root = materialize_root(ref, load_base)
    if ref.false_friend:
        return synthesize_like(root, np.random.default_rng(ref.seed), ref.false_friend_method)
    if ref.split is not None:
        train, test = m.split_rows(
            root, np.random.default_rng(ref.split.seed), test_frac=ref.split.test_frac
        )
        root = (train if ref.split.part == "train" else test).child
    return _apply(root, ref.steps, ref.seed)


def synthesize_like(
    df: pd.DataFrame, rng: np.random.Generator, method: FalseFriendMethod = "normal-v1"
) -> pd.DataFrame:
    """A 'false friend': same column names and dtypes, values drawn independently per column."""
    if method == "quantile-v2":
        return _synthesize_quantile(df, rng)
    return _synthesize_normal(df, rng)


def _synthesize_normal(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Benchmark v1 method. Kept unchanged so v1 recipes replay exactly.

    Numeric columns: drawn from a normal with the column's mean and std, rounded to the
    column's typical decimal places (integers stay integers), missing rate kept.
    Other columns: categories drawn with the column's observed frequencies.
    Rows are independent of the source, so no source row is reproduced except by chance.
    """
    n = len(df)
    out: dict[str, pd.Series] = {}
    for col in df.columns:
        s = df[col]
        miss = s.isna().to_numpy()
        present = s[~miss]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            vals = present.to_numpy(dtype=np.float64)
            mu = float(vals.mean()) if vals.size else 0.0
            sd = float(vals.std()) if vals.size else 1.0
            draw = rng.normal(mu, sd if sd > 0 else 1.0, n)
            if pd.api.types.is_integer_dtype(s):
                lo, hi = (vals.min(), vals.max()) if vals.size else (0.0, 1.0)
                ints = np.clip(np.round(draw), lo, hi).astype(np.int64)
                series = pd.Series(ints, dtype="Int64")
                series[rng.random(n) < miss.mean()] = pd.NA
                if not series.isna().any() and s.dtype.kind in "iu":
                    series = series.astype(np.int64)
            else:
                decimals = _typical_decimals(vals)
                draw = np.round(draw, decimals)
                draw[rng.random(n) < miss.mean()] = np.nan
                series = pd.Series(draw, dtype=np.float64)
        else:
            counts = present.value_counts(normalize=True)
            if counts.empty:
                series = pd.Series([pd.NA] * n, dtype="string")
            else:
                picks = rng.choice(np.arange(len(counts)), size=n, p=counts.to_numpy())
                series = pd.Series(np.asarray(counts.index, dtype=object)[picks])
                series = series.astype(s.dtype) if s.dtype != object else series
                series[rng.random(n) < miss.mean()] = None
        out[col] = series.reset_index(drop=True)
    return pd.DataFrame(out)


def _typical_decimals(vals: np.ndarray, cap: int = 6) -> int:
    """Most common number of decimal places among the values (0..cap)."""
    if vals.size == 0:
        return 0
    sample = vals[: min(vals.size, 2000)]
    counts = np.zeros(cap + 1, dtype=int)
    for v in sample:
        for d in range(cap + 1):
            if abs(round(float(v), d) - float(v)) < 1e-9 * max(1.0, abs(float(v))):
                counts[d] += 1
                break
        else:
            counts[cap] += 1
    return int(np.argmax(counts))


LOW_CARDINALITY = 50


def _synthesize_quantile(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Benchmark v2 method: each column follows its real distribution, rows are independent.

    - Columns with at most 50 distinct values (categories, codes, small counts): values drawn
      with the column's observed frequencies.
    - Other numeric columns: drawn through the column's empirical quantile function (a
      uniform draw, then linear interpolation between observed values), then rounded to the
      column's typical decimals. So range, shape and precision match the source, but most
      values are new.
    - The missing rate is kept per column. dtypes are kept.
    """
    n = len(df)
    out: dict[str, pd.Series] = {}
    for col in df.columns:
        s = df[col]
        miss_rate = float(s.isna().mean())
        present = s.dropna()
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if present.empty:
            series = s.reset_index(drop=True).copy()
        elif not numeric or present.nunique() <= LOW_CARDINALITY:
            counts = present.value_counts(normalize=True, sort=True)
            picks = rng.choice(len(counts), size=n, p=counts.to_numpy())
            series = pd.Series(np.asarray(counts.index, dtype=object)[picks])
            mask = rng.random(n) < miss_rate
            if mask.any():
                series[mask] = None
            series = series.astype(s.dtype) if s.dtype != object else series
        else:
            vals = present.to_numpy(dtype=np.float64)
            draw = np.quantile(vals, rng.random(n))
            if pd.api.types.is_integer_dtype(s):
                draw = np.round(draw)
            else:
                draw = np.round(draw, _typical_decimals_v2(vals))
            mask = rng.random(n) < miss_rate
            if s.dtype.kind == "f":
                draw[mask] = np.nan
                series = pd.Series(draw).astype(s.dtype)
            else:  # integer: numpy int (never missing) or nullable Int
                series = pd.Series(draw.astype(np.int64), dtype="Int64")
                series[mask] = pd.NA
                series = series.astype(s.dtype)
        out[col] = series.reset_index(drop=True)
    return pd.DataFrame(out)


def _typical_decimals_v2(vals: np.ndarray, cap: int = 6) -> int:
    """Like ``_typical_decimals`` but tolerant of float32 storage (0.123 -> 3, not 6)."""
    if vals.size == 0:
        return 0
    sample = vals[: min(vals.size, 2000)]
    counts = np.zeros(cap + 1, dtype=int)
    for v in sample:
        fv = float(v)
        for d in range(cap + 1):
            if abs(round(fv, d) - fv) <= 1e-6 * max(1.0, abs(fv)):
                counts[d] += 1
                break
        else:
            counts[cap] += 1
    return int(np.argmax(counts))


def table_digest(df: pd.DataFrame) -> str:
    """sha256 over column names, dtypes and per-row hashes. Detects any change in a rebuilt
    table (for example after a change to the mutation library). It is one hash of a whole
    table, so it reveals no single value."""
    h = hashlib.sha256()
    h.update("\x1f".join(f"{c}:{df[c].dtype}" for c in df.columns).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()
