"""Contract tests for datasetdna/canonical/canonicalize.py (OWNER). See docs/contracts/canonical.md.

Skipped until the owner creates the module (`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module
from tests.tables import make_table

pytestmark = pytest.mark.owner_pending
t = import_owner_module("datasetdna.canonical.types")
c = import_owner_module("datasetdna.canonical.canonicalize")

K = t.ColumnKind


def info(table: Any, name: str) -> Any:
    return next(ci for ci in table.columns if ci.name == name)


# ----------------------------------------------------------------------------- clean_column


def test_clean_bool() -> None:
    out = c.clean_column(pd.Series([True, False, True]))
    assert str(out.dtype) == "boolean"
    assert out.tolist() == [True, False, True]


def test_clean_object_bool_with_missing_v12() -> None:
    # Parquet delivers a true/false column with missing values as object dtype (contract v1.2).
    out = c.clean_column(pd.Series([True, False, None, True], dtype=object))
    assert str(out.dtype) == "boolean"
    assert out.isna().tolist() == [False, False, True, False]
    assert out.dropna().tolist() == [True, False, True]


def test_clean_object_numpy_bools_v12() -> None:
    out = c.clean_column(pd.Series([np.True_, np.False_, None], dtype=object))
    assert str(out.dtype) == "boolean" and out.isna().tolist() == [False, False, True]


def test_clean_object_mixed_bool_and_int_is_not_boolean_v12() -> None:
    out = c.clean_column(pd.Series([True, 1, None], dtype=object))
    assert str(out.dtype) != "boolean"


def test_parquet_bool_with_nulls_keeps_kind_v12() -> None:
    import pyarrow as pa  # type: ignore[import-untyped]

    with_nulls = pa.table({"flag": [True, False, None, True], "v": [1.5, 2.5, 3.5, 4.5]})
    without = pa.table({"flag": [True, False, False, True], "v": [1.5, 2.5, 3.5, 4.5]})
    a = c.canonicalize(with_nulls.to_pandas())
    b = c.canonicalize(without.to_pandas())
    assert info(a, "flag").kind == info(b, "flag").kind == K.BOOLEAN
    assert str(a.data["flag"].dtype) == "boolean"
    assert info(a, "flag").n_missing == 1


def test_clean_float16_shortest_repr_v12() -> None:
    out = c.clean_column(pd.Series([0.1, 0.2, 0.3], dtype="float16"))
    assert str(out.dtype) == "float64"
    assert out.tolist() == [0.1, 0.2, 0.3]
    ct = c.canonicalize(pd.DataFrame({"x": pd.Series([0.1, 0.25], dtype="float16")}))
    assert info(ct, "x").decimals == 2


def test_clean_int_and_whole_float_become_int64() -> None:
    a = c.clean_column(pd.Series([1, 2, 3], dtype="int64"))
    b = c.clean_column(pd.Series([1.0, 2.0, 3.0]))
    assert str(a.dtype) == str(b.dtype) == "Int64"
    pd.testing.assert_series_equal(a, b)


def test_clean_float_with_missing_and_non_finite() -> None:
    out = c.clean_column(pd.Series([1.5, np.nan, np.inf, -np.inf, -0.0]))
    assert str(out.dtype) == "float64"
    assert out.isna().tolist() == [False, True, True, True, False]
    assert out.iloc[4] == 0.0 and not np.signbit(out.iloc[4])


def test_clean_negative_zero_in_whole_column() -> None:
    out = c.clean_column(pd.Series([-0.0, 1.0]))
    assert str(out.dtype) == "Int64" and out.tolist() == [0, 1]


def test_clean_float32_shortest_repr() -> None:
    out = c.clean_column(pd.Series([0.1, 2.675], dtype="float32"))
    assert str(out.dtype) == "float64"
    assert out.tolist() == [0.1, 2.675]


def test_clean_nullable_int_and_float() -> None:
    a = c.clean_column(pd.Series([1, None, 3], dtype="Int8"))
    assert str(a.dtype) == "Int64" and a.isna().tolist() == [False, True, False]
    b = c.clean_column(pd.Series([1.5, None], dtype="Float32"))
    assert str(b.dtype) == "float64" and b.iloc[0] == 1.5 and np.isnan(b.iloc[1])


def test_clean_text_normalizes_and_marks_missing() -> None:
    raw = pd.Series(
        [" Paris ", "e\u0301t\u00e9", "?", "NA", "   ", None, "New\t York"], dtype=object
    )
    out = c.clean_column(raw)
    assert str(out.dtype) == "string"
    assert out.tolist()[:2] == ["Paris", "\u00e9t\u00e9"]
    assert out.isna().tolist() == [False, False, True, True, True, True, False]
    assert out.iloc[6] == "New York"


def test_clean_numbers_stored_as_text() -> None:
    out = c.clean_column(pd.Series(["1", " 2 ", "3.0", "?"], dtype="string"))
    assert str(out.dtype) == "Int64" and out.tolist()[:3] == [1, 2, 3] and out.isna().iloc[3]
    out2 = c.clean_column(pd.Series(["1e3", " -2.5 ", ".5"]))
    assert str(out2.dtype) == "float64" and out2.tolist() == [1000.0, -2.5, 0.5]


def test_clean_mixed_object_column() -> None:
    out = c.clean_column(pd.Series([1, "2", None], dtype=object))
    expected = pd.Series([1, 2, None], dtype="Int64")
    pd.testing.assert_series_equal(out, expected)


@pytest.mark.parametrize("bad", ["inf", "1_000", "1,000", "0x1A", "abc"])
def test_clean_text_that_only_looks_numeric_stays_text(bad: str) -> None:
    out = c.clean_column(pd.Series(["1", "2", bad]))
    assert str(out.dtype) == "string"


def test_clean_large_integers_stay_float() -> None:
    out = c.clean_column(pd.Series([2**53, 1], dtype="int64"))
    assert str(out.dtype) == "float64"


def test_clean_all_missing() -> None:
    num = c.clean_column(pd.Series([np.nan, np.nan]))
    assert str(num.dtype) == "float64" and num.isna().all()
    txt = c.clean_column(pd.Series([None, "?"], dtype=object))
    assert str(txt.dtype) == "string" and txt.isna().all()


def test_clean_keeps_length_and_index_and_input() -> None:
    raw = pd.Series([" a", "b "], index=[10, 20])
    before = raw.copy()
    out = c.clean_column(raw)
    assert list(out.index) == [10, 20]
    pd.testing.assert_series_equal(raw, before)


# ----------------------------------------------------------------------------- canonicalize


def test_canonical_table_fields() -> None:
    assert [f.name for f in dataclasses.fields(c.CanonicalTable)] == ["data", "columns", "n_rows"]
    ct = c.canonicalize(make_table(50))
    with pytest.raises(dataclasses.FrozenInstanceError):
        ct.n_rows = 1


def test_canonicalize_mixed_table() -> None:
    df = make_table(200)
    ct = c.canonicalize(df)
    assert ct.n_rows == 200 and len(ct.data) == 200
    assert isinstance(ct.data.index, pd.RangeIndex) and ct.data.index.start == 0
    kinds = {ci.name: ci.kind for ci in ct.columns}
    assert kinds == {
        "age": K.NUMERIC,
        "income": K.NUMERIC,
        "city": K.CATEGORICAL,
        "score": K.NUMERIC,
        "label": K.NUMERIC,
    }
    assert str(ct.data["age"].dtype) == "Int64"
    assert str(ct.data["income"].dtype) == "float64"
    assert str(ct.data["city"].dtype) == "string"
    assert info(ct, "income").decimals == 2
    assert info(ct, "age").decimals == 0
    assert info(ct, "city").decimals is None
    assert info(ct, "income").n_missing == int(df["income"].isna().sum())
    assert info(ct, "city").n_distinct == 5 and info(ct, "city").low_cardinality
    assert info(ct, "label").low_cardinality and not info(ct, "score").low_cardinality


def test_canonicalize_drops_id_constant_empty() -> None:
    df = pd.DataFrame(
        {
            "row_id": np.arange(100),
            "const": ["x"] * 100,
            "empty": [None] * 100,
            "value": np.linspace(0, 1, 100).round(3),
        }
    )
    ct = c.canonicalize(df)
    assert list(ct.data.columns) == ["value"]
    assert [ci.name for ci in ct.columns] == ["row_id", "const", "empty", "value"]
    assert [ci.kind for ci in ct.columns] == [K.ID, K.CONSTANT, K.EMPTY, K.NUMERIC]
    assert [ci.kept for ci in ct.columns] == [False, False, False, True]


def test_canonicalize_boolean_output() -> None:
    df = pd.DataFrame({"flag": [0, 1, 1, 0], "b": [True, False, True, True], "v": [1.5, 2, 3, 4]})
    ct = c.canonicalize(df)
    assert str(ct.data["flag"].dtype) == "boolean"
    assert ct.data["flag"].tolist() == [False, True, True, False]
    assert info(ct, "flag").kind == K.BOOLEAN and info(ct, "flag").low_cardinality
    assert info(ct, "flag").decimals is None


def test_canonicalize_text_column_not_low_cardinality() -> None:
    df = pd.DataFrame({"note": [f"note {i}" for i in range(80)], "v": np.arange(80) * 1.5})
    ct = c.canonicalize(df)
    assert info(ct, "note").kind == K.TEXT and not info(ct, "note").low_cardinality


def test_canonicalize_normalizes_names_and_rejects_duplicates() -> None:
    ct = c.canonicalize(pd.DataFrame({" a  b ": [1.5, 2.5], "c": [1.5, 3.5]}))
    assert list(ct.data.columns) == ["a b", "c"]
    with pytest.raises(ValueError):
        c.canonicalize(pd.DataFrame({"a": [1.5], " a": [2.5]}))
    dup = pd.DataFrame([[1.5, 2.5]], columns=["a", "a"])
    with pytest.raises(ValueError):
        c.canonicalize(dup)


def test_canonicalize_does_not_modify_input() -> None:
    df = make_table(60)
    before = df.copy()
    c.canonicalize(df)
    pd.testing.assert_frame_equal(df, before)


def test_canonicalize_empty_frames() -> None:
    no_rows = c.canonicalize(pd.DataFrame({"a": pd.Series([], dtype="float64"), "b": []}))
    assert no_rows.n_rows == 0 and no_rows.data.shape == (0, 0)
    assert all(ci.kind == K.EMPTY for ci in no_rows.columns)
    no_cols = c.canonicalize(pd.DataFrame(index=range(5)))
    assert no_cols.columns == () and no_cols.data.shape[1] == 0 and no_cols.n_rows == 5


def test_canonicalize_unicode() -> None:
    df = pd.DataFrame(
        {"城市": ["東京", "大阪", "東京", "🙂"] * 5, "naïve": [0.5, 1.5, 2.5, 3.5] * 5}
    )
    ct = c.canonicalize(df)
    assert list(ct.data.columns) == ["城市", "naïve"]
    assert info(ct, "城市").kind == K.CATEGORICAL and info(ct, "城市").n_distinct == 3


def test_max_categories_parameter() -> None:
    df = pd.DataFrame({"c": [f"v{i % 60}" for i in range(120)], "v": np.arange(120) * 0.5})
    assert info(c.canonicalize(df), "c").kind == K.TEXT
    ct = c.canonicalize(df, max_categories=60)
    assert info(ct, "c").kind == K.CATEGORICAL and info(ct, "c").low_cardinality


# ----------------------------------------------------------------------------- equivalences


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (pd.Series([1, 2, 3], dtype="int64"), pd.Series([1.0, 2.0, 3.0])),
        (pd.Series([" Paris ", "Lyon", "Paris"]), pd.Series(["Paris", "Lyon", "Paris"])),
        (pd.Series(["e\u0301", "a", "e\u0301"]), pd.Series(["\u00e9", "a", "\u00e9"])),
        (pd.Series([0.1, 0.7, 0.3], dtype="float32"), pd.Series([0.1, 0.7, 0.3])),
        (pd.Series([1, "2", None, 4], dtype=object), pd.Series([1, 2, None, 4], dtype="Int64")),
        (pd.Series([-0.0, 1.5, 2.5]), pd.Series([0.0, 1.5, 2.5])),
        (pd.Series([0.1, 0.7, 0.3], dtype="float16"), pd.Series([0.1, 0.7, 0.3])),
        (
            pd.Series([True, False, None, True], dtype=object),
            pd.Series([True, False, None, True], dtype="boolean"),
        ),
    ],
)
def test_representation_free(left: pd.Series, right: pd.Series) -> None:
    other = pd.Series(np.arange(len(left)) * 1.5)
    a = c.canonicalize(pd.DataFrame({"x": left, "o": other}))
    b = c.canonicalize(pd.DataFrame({"x": right, "o": other}))
    pd.testing.assert_frame_equal(a.data, b.data)
    assert a.columns == b.columns


# ----------------------------------------------------------------------------- golden example


def test_golden_tables() -> None:
    g = build_golden()
    a = c.canonicalize(g.tables["A"])
    assert {ci.name: ci.kind for ci in a.columns} == {
        "age": K.NUMERIC,
        "income": K.NUMERIC,
        "city": K.CATEGORICAL,
        "bought": K.BOOLEAN,
    }
    assert info(a, "age").decimals == 0 and info(a, "income").decimals == 0
    b = c.canonicalize(g.tables["B"])
    assert info(b, "row_id").kind == K.ID
    assert "row_id" not in b.data.columns
    assert set(b.data.columns) == {"age", "income", "bought"}
    e = c.canonicalize(g.tables["E"])
    assert info(e, "flag").kind == K.BOOLEAN and info(e, "station").kind == K.CATEGORICAL
    assert info(e, "temperature_c").decimals == 2
