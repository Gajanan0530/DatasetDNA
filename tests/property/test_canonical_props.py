"""Property tests for the canonicalizer (OWNER): invariants 1-7 of contracts/canonical.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
t = import_owner_module("datasetdna.canonical.types")
c = import_owner_module("datasetdna.canonical.canonicalize")

WORDS = ["Paris", " Paris", "lyon", "東京", "e\u0301", "?", "NA", "", "São  Paulo"]


@st.composite
def frames(draw: st.DrawFn) -> pd.DataFrame:
    n = draw(st.integers(min_value=0, max_value=40))
    cols: dict[str, pd.Series] = {}
    n_cols = draw(st.integers(min_value=1, max_value=5))
    for j in range(n_cols):
        kind = draw(st.sampled_from(["int", "float", "text", "bool", "numtext", "id", "const"]))
        name = f"c{j}" if kind != "id" else f"row_id_{j}"
        if kind == "int":
            vals = draw(st.lists(st.integers(-1000, 1000), min_size=n, max_size=n))
            cols[name] = pd.Series(vals, dtype="int64")
        elif kind == "float":
            vals_f = draw(
                st.lists(
                    st.one_of(st.floats(-1e6, 1e6, allow_nan=False), st.just(float("nan"))),
                    min_size=n,
                    max_size=n,
                )
            )
            cols[name] = pd.Series(np.round(np.array(vals_f, dtype=np.float64), 3))
        elif kind == "text":
            cols[name] = pd.Series(
                draw(st.lists(st.sampled_from(WORDS), min_size=n, max_size=n)), dtype=object
            )
        elif kind == "bool":
            cols[name] = pd.Series(draw(st.lists(st.booleans(), min_size=n, max_size=n)))
        elif kind == "numtext":
            ints = draw(st.lists(st.integers(0, 99), min_size=n, max_size=n))
            cols[name] = pd.Series([f" {v} " for v in ints], dtype=object)
        elif kind == "id":
            cols[name] = pd.Series(np.arange(n) + 7, dtype="int64")
        else:
            cols[name] = pd.Series(["same"] * n, dtype=object)
    return pd.DataFrame(cols)


def assert_tables_equal(a: object, b: object) -> None:
    pd.testing.assert_frame_equal(a.data, b.data)  # type: ignore[attr-defined]
    assert a.columns == b.columns  # type: ignore[attr-defined]
    assert a.n_rows == b.n_rows  # type: ignore[attr-defined]


@given(frames())
def test_deterministic(df: pd.DataFrame) -> None:
    assert_tables_equal(c.canonicalize(df), c.canonicalize(df.copy()))


@given(frames(), st.randoms(use_true_random=False))
def test_row_order_free(df: pd.DataFrame, rnd: object) -> None:
    perm = list(range(len(df)))
    rnd.shuffle(perm)  # type: ignore[attr-defined]
    base = c.canonicalize(df)
    shuffled = c.canonicalize(df.iloc[perm].reset_index(drop=True))
    assert shuffled.columns == base.columns
    expected = base.data.iloc[perm].reset_index(drop=True)
    pd.testing.assert_frame_equal(shuffled.data, expected)


@given(frames(), st.randoms(use_true_random=False))
def test_column_order_free(df: pd.DataFrame, rnd: object) -> None:
    cols = list(df.columns)
    rnd.shuffle(cols)  # type: ignore[attr-defined]
    base = c.canonicalize(df)
    shuffled = c.canonicalize(df[cols])
    assert set(shuffled.columns) == set(base.columns)
    assert set(shuffled.data.columns) == set(base.data.columns)
    for col in base.data.columns:
        pd.testing.assert_series_equal(shuffled.data[col], base.data[col])


@given(frames())
def test_idempotent(df: pd.DataFrame) -> None:
    once = c.canonicalize(df)
    twice = c.canonicalize(once.data)
    pd.testing.assert_frame_equal(twice.data, once.data)


@given(frames())
def test_structure(df: pd.DataFrame) -> None:
    ct = c.canonicalize(df)
    assert ct.n_rows == len(df) == len(ct.data)
    assert list(ct.data.columns) == [ci.name for ci in ct.columns if ci.kept]
    assert len(ct.columns) == df.shape[1]
    allowed = {"Int64", "float64", "boolean", "string"}
    for col in ct.data.columns:
        assert str(ct.data[col].dtype) in allowed
    for ci in ct.columns:
        assert ci.kept == (ci.kind not in t.DROPPED_KINDS)
        assert (ci.decimals is not None) == (ci.kind == t.ColumnKind.NUMERIC)
        assert 0 <= ci.n_missing <= len(df) and 0 <= ci.n_distinct <= len(df)
        if ci.kind == t.ColumnKind.BOOLEAN:
            assert ci.low_cardinality
        if ci.kind in (t.ColumnKind.TEXT, t.ColumnKind.ID):
            assert not ci.low_cardinality


@given(frames())
def test_input_not_modified(df: pd.DataFrame) -> None:
    before = df.copy()
    c.canonicalize(df)
    pd.testing.assert_frame_equal(df, before)
