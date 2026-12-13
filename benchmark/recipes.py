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
        return synthesize_like(root, np.random.default_rng(ref.seed))
    if ref.split is not None:
        train, test = m.split_rows(
            root, np.random.default_rng(ref.split.seed), test_frac=ref.split.test_frac
        )
        root = (train if ref.split.part == "train" else test).child
    return _apply(root, ref.steps, ref.seed)


def synthesize_like(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """A 'false friend': same column names and dtypes, values drawn independently per column.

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
