"""Property tests for benchmark/mutations.py (OWNER module). See docs/contracts/mutations.md.

Hypothesis builds many small random tables; each test states a rule that must hold for all of them.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
m = import_owner_module("benchmark.mutations")

ALPHABET = ["a", "b", "é", "東", "ß", "z"]


@st.composite
def tables(draw: st.DrawFn, min_rows: int = 2, max_rows: int = 40) -> pd.DataFrame:
    n = draw(st.integers(min_rows, max_rows))
    ints = draw(st.lists(st.integers(-1_000, 1_000), min_size=n, max_size=n))
    floats = draw(
        st.lists(
            st.one_of(st.none(), st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)),
            min_size=n,
            max_size=n,
        )
    )
    # Column "f" always has at least one real number. An all-missing column is a
    # separate, deliberate case (contract v1.2: value mutations raise ValueError on it),
    # covered by tests/unit/test_mutations.py::test_all_missing_numeric_column_raises.
    if all(v is None for v in floats):
        floats[draw(st.integers(0, n - 1))] = draw(
            st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)
        )
    strs = draw(st.lists(st.one_of(st.none(), st.sampled_from(ALPHABET)), min_size=n, max_size=n))
    target = draw(st.lists(st.integers(0, 3), min_size=n, max_size=n))
    return pd.DataFrame(
        {
            "i": pd.Series(ints, dtype=np.int64),
            "f": pd.Series([np.nan if v is None else v for v in floats], dtype=np.float64),
            "s": pd.Series([pd.NA if v is None else v for v in strs], dtype="string"),
            "t": pd.Series(target, dtype=np.int64),
        }
    )


seeds = st.integers(0, 2**32 - 1)


def gen(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def rows_from_parent(parent: pd.DataFrame, res: Any, cols: list[str]) -> pd.DataFrame:
    return cast(pd.DataFrame, parent.iloc[res.row_map][cols].reset_index(drop=True))


# ----------------------------------------------------------------------------- copy and subsets


@given(df=tables(), seed=seeds)
def test_shuffle_keeps_every_row_once(df: pd.DataFrame, seed: int) -> None:
    res = m.shuffle(df, gen(seed))
    assert sorted(res.row_map.tolist()) == list(range(len(df)))
    pd.testing.assert_frame_equal(res.child, rows_from_parent(df, res, list(res.child.columns)))


@given(df=tables(), seed=seeds, frac=st.floats(0.01, 0.99))
def test_sample_rows_is_a_true_row_subset(df: pd.DataFrame, seed: int, frac: float) -> None:
    res = m.sample_rows(df, gen(seed), frac=frac)
    assert 1 <= len(res.child) < len(df)
    assert len(set(res.row_map.tolist())) == len(res.row_map)
    pd.testing.assert_frame_equal(res.child, rows_from_parent(df, res, list(df.columns)))


@given(df=tables(), seed=seeds, test_frac=st.floats(0.01, 0.99))
def test_split_rows_partitions(df: pd.DataFrame, seed: int, test_frac: float) -> None:
    assume(int(np.floor(test_frac * len(df))) < len(df))
    train, test = m.split_rows(df, gen(seed), test_frac=test_frac)
    both = sorted(np.concatenate([train.row_map, test.row_map]).tolist())
    assert both == list(range(len(df)))
    assert len(train.child) >= 1 and len(test.child) >= 1


@given(
    df=tables(),
    seed=seeds,
    keep=st.sets(st.sampled_from(["i", "f", "s", "t"]), min_size=1, max_size=3),
)
def test_drop_columns_is_a_true_column_subset(df: pd.DataFrame, seed: int, keep: set[str]) -> None:
    drop = [c for c in df.columns if c not in keep]
    res = m.drop_columns(df, gen(seed), columns=drop)
    assert set(res.child.columns) == keep
    pd.testing.assert_frame_equal(res.child, rows_from_parent(df, res, list(res.child.columns)))


@given(df=tables(), seed=seeds, keep_frac=st.floats(0.05, 0.95))
def test_filter_rows_numeric_respects_threshold(
    df: pd.DataFrame, seed: int, keep_frac: float
) -> None:
    thr = np.quantile(df["i"].to_numpy(), keep_frac, method="lower")
    n_keep = int((df["i"] <= thr).sum())
    if n_keep == len(df):
        with pytest.raises(ValueError):
            m.filter_rows(df, gen(seed), column="i", keep_frac=keep_frac)
        return
    res = m.filter_rows(df, gen(seed), column="i", keep_frac=keep_frac)
    assert len(res.child) == n_keep
    assert (res.child["i"] <= thr).all()


# ----------------------------------------------------------------------------- numeric


@given(df=tables(), seed=seeds, step=st.sampled_from([0.01, 0.5, 1.0, 10.0, 1000.0]))
def test_round_is_idempotent_and_close(df: pd.DataFrame, seed: int, step: float) -> None:
    once = m.round_numeric(df, gen(seed), column="f", step=step)
    twice = m.round_numeric(once.child, gen(seed), column="f", step=step)
    pd.testing.assert_series_equal(once.child["f"], twice.child["f"])
    diff = (once.child["f"] - df["f"]).abs().dropna()
    assert (diff <= step / 2 + 1e-9 * max(1.0, float(df["f"].abs().max()))).all()
    assert once.child["f"].isna().equals(df["f"].isna())


@given(
    df=tables(),
    seed=seeds,
    n_bins=st.integers(2, 6),
    strategy=st.sampled_from(["uniform", "quantile"]),
)
def test_bins_are_monotone(df: pd.DataFrame, seed: int, n_bins: int, strategy: str) -> None:
    assume(df["i"].nunique() >= 2)
    res = m.bin_numeric(df, gen(seed), column="i", n_bins=n_bins, strategy=strategy)
    codes = res.child["i"].astype(int).to_numpy()
    order = np.argsort(df["i"].to_numpy(), kind="stable")
    assert (np.diff(codes[order]) >= 0).all()
    assert codes.min() >= 0 and codes.max() <= n_bins - 1


@given(df=tables(), seed=seeds, factor=st.floats(-100, 100).filter(lambda x: abs(x) > 1e-3))
def test_scale_is_invertible(df: pd.DataFrame, seed: int, factor: float) -> None:
    res = m.scale_numeric(df, gen(seed), column="f", factor=factor, offset=3.0)
    back = (res.child["f"] - 3.0) / factor
    np.testing.assert_allclose(back.to_numpy(), df["f"].to_numpy(), rtol=1e-9, atol=1e-6)


# ----------------------------------------------------------------------------- recode


@given(df=tables(), seed=seeds)
def test_recode_is_a_bijection(df: pd.DataFrame, seed: int) -> None:
    assume(df["s"].notna().any())
    res = m.recode_categories(df, gen(seed), column="s")
    mask = df["s"].notna().to_numpy()
    p = df["s"][mask].tolist()
    c = res.child["s"][mask].tolist()
    forward: dict[Any, Any] = {}
    backward: dict[Any, Any] = {}
    for a, b in zip(p, c, strict=True):
        assert forward.setdefault(a, b) == b
        assert backward.setdefault(b, a) == a
    assert res.child["s"].isna().equals(df["s"].isna())


# ------------------------------------------------------------------- determinism and lineage


@given(df=tables(min_rows=4), seed=seeds)
def test_compose_is_deterministic_and_traces_rows(df: pd.DataFrame, seed: int) -> None:
    steps = [
        (m.sample_rows, {"frac": 0.5}),
        (m.drop_columns, {"columns": ["s"]}),
        # Round "i" (never missing), not "f": after sampling, "f" can be all-missing,
        # which round_numeric rightly refuses (contract v1.2).
        (m.round_numeric, {"column": "i", "step": 10.0}),
        (m.shuffle, {}),
    ]
    a = m.compose(df, gen(seed), steps)
    b = m.compose(df, gen(seed), steps)
    pd.testing.assert_frame_equal(a.child, b.child)
    np.testing.assert_array_equal(a.row_map, b.row_map)
    # untouched columns trace back to the original rows (NaN in "f" compares equal)
    for col in ["f", "t"]:
        expected = df[col].iloc[a.row_map].reset_index(drop=True)
        pd.testing.assert_series_equal(a.child[col], expected, check_names=False)
    assert a.labels == frozenset(
        {m.Label.ROW_SUBSET, m.Label.COLUMN_SUBSET, m.Label.NUMERIC_TRANSFORM}
    )


@given(df=tables(), seed=seeds)
def test_input_never_modified(df: pd.DataFrame, seed: int) -> None:
    before = df.copy(deep=True)
    m.shuffle(df, gen(seed))
    m.sample_rows(df, gen(seed), frac=0.5)
    m.round_numeric(df, gen(seed), column="f", step=1.0)
    m.add_id_column(df, gen(seed))
    pd.testing.assert_frame_equal(df, before)


@given(
    df=tables(),
    seed=seeds,
    decimals=st.integers(0, 4),
)
def test_round_to_power_of_ten_gives_clean_decimals(
    df: pd.DataFrame, seed: int, decimals: int
) -> None:
    step = 10.0**-decimals
    out = m.round_numeric(df, gen(seed), column="f", step=step).child["f"].dropna()
    for v in out.tolist():
        assert v == float(f"{v:.{decimals}f}"), f"{v!r} is not a clean {decimals}-decimal number"
