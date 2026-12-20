"""Contract tests for datasetdna/canonical/types.py (OWNER). See docs/contracts/canonical.md.

Skipped until the owner creates the module (`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pandas as pd
import pytest

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
t = import_owner_module("datasetdna.canonical.types")

K = t.ColumnKind


# ----------------------------------------------------------------------------- constants and types


def test_constants() -> None:
    assert t.MAX_CATEGORIES == 50
    assert t.MAX_DECIMALS == 10
    assert frozenset({"", "?", "na", "n/a", "nan", "null", "none"}) == t.MISSING_TOKENS
    assert frozenset({"id", "uuid", "idx", "index", "key"}) == t.ID_NAME_TOKENS
    assert frozenset({K.ID, K.CONSTANT, K.EMPTY}) == t.DROPPED_KINDS


def test_column_kind_members() -> None:
    names = ["NUMERIC", "CATEGORICAL", "TEXT", "BOOLEAN", "ID", "CONSTANT", "EMPTY"]
    assert [k.name for k in K] == names
    assert all(k.value == k.name for k in K)
    assert K("NUMERIC") is K.NUMERIC


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("1", True),
        ("-2.5", True),
        ("+3.", True),
        (".5", True),
        ("1e3", True),
        ("1.5E-7", True),
        ("inf", False),
        ("nan", False),
        ("1_000", False),
        ("1,000", False),
        ("0x1A", False),
        ("1.2.3", False),
        ("", False),
        ("e5", False),
    ],
)
def test_number_pattern(text: str, ok: bool) -> None:
    assert (re.fullmatch(t.NUMBER_PATTERN, text) is not None) is ok


def test_column_info_is_frozen_and_kept() -> None:
    info = t.ColumnInfo(
        name="a", kind=K.NUMERIC, n_missing=0, n_distinct=3, decimals=0, low_cardinality=True
    )
    assert info.kept
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.name = "b"
    for kind in (K.ID, K.CONSTANT, K.EMPTY):
        assert not dataclasses.replace(info, kind=kind).kept
    assert [f.name for f in dataclasses.fields(t.ColumnInfo)] == [
        "name",
        "kind",
        "n_missing",
        "n_distinct",
        "decimals",
        "low_cardinality",
    ]


# ----------------------------------------------------------------------------- text and names


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Paris", "Paris"),
        ("  Paris  ", "Paris"),
        ("São\t\tPaulo", "São Paulo"),
        ("New \n York", "New York"),
        ("e\u0301", "\u00e9"),  # NFD -> NFC
        ("PARIS", "PARIS"),  # case kept
        ("東京", "東京"),
        ("🙂 ok", "🙂 ok"),
        ("", None),
        ("   ", None),
        ("?", None),
        (" NA ", None),
        ("n/a", None),
        ("NaN", None),
        ("Null", None),
        ("None", None),
        ("nan value", "nan value"),
    ],
)
def test_normalize_text(raw: str, expected: str | None) -> None:
    assert t.normalize_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("age", "age"),
        ("  age ", "age"),
        ("first  name", "first name"),
        (3, "3"),
        ("e\u0301", "\u00e9"),
        ("", ""),
        ("?", "?"),  # names are never turned into None
    ],
)
def test_normalize_name(raw: object, expected: str) -> None:
    assert t.normalize_name(raw) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("row_id", True),
        ("customerID", True),
        ("Id", True),
        ("ID", True),
        ("Unnamed: 0", True),
        ("index", True),
        ("record-uuid", True),
        ("primaryKey", True),
        ("user idx", True),
        ("paid", False),
        ("valid", False),
        ("idea", False),
        ("id_number", False),
        ("income", False),
        ("Unnamed: 1", False),
        ("", False),
    ],
)
def test_looks_like_id_name(name: str, expected: bool) -> None:
    assert t.looks_like_id_name(name) is expected


# ----------------------------------------------------------------------------- decimals


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.0, 2.0], 0),
        ([0.1, 0.2], 1),
        ([1.5, 2.25], 2),
        ([123456.789], 3),
        ([-0.05, 3.0], 2),
        ([1 / 3], 10),
        ([], 0),
        ([1e15, 2.5], 1),
        ([0.1 + 0.2], 1),  # 0.30000000000000004 is 1 decimal within tolerance
    ],
)
def test_decimal_places(values: list[float], expected: int) -> None:
    assert t.decimal_places(np.array(values, dtype=np.float64)) == expected


def test_decimal_places_respects_cap() -> None:
    assert t.decimal_places(np.array([1 / 3]), max_decimals=4) == 4
    assert t.decimal_places(np.array([0.125]), max_decimals=2) == 2


def test_decimal_places_order_free() -> None:
    vals = np.array([0.5, 1.25, 3.125, 10.0])
    assert t.decimal_places(vals) == t.decimal_places(vals[::-1]) == 3


# ----------------------------------------------------------------------------- infer_kind


def s(values: list[object], dtype: str) -> pd.Series:
    return pd.Series(values, dtype=dtype)


@pytest.mark.parametrize(
    ("values", "dtype", "name", "expected"),
    [
        ([None, None], "float64", "x", K.EMPTY),
        ([pd.NA, pd.NA], "string", "x", K.EMPTY),
        ([], "Int64", "x", K.EMPTY),
        ([5, 5, None], "Int64", "x", K.CONSTANT),
        (["a", "a"], "string", "x", K.CONSTANT),
        ([True, False, None], "boolean", "x", K.BOOLEAN),
        ([0, 1, 1, None], "Int64", "x", K.BOOLEAN),
        ([1, 2, 1], "Int64", "x", K.NUMERIC),  # 1/2 coded: not 0/1, so numeric
        ([1.5, 2.5, 3.5], "float64", "x", K.NUMERIC),
        ([1.5, 2.5, 3.5], "float64", "row_id", K.NUMERIC),  # float never ID
        (["a", "b", "c"], "string", "x", K.CATEGORICAL),
        ([0, 1], "Int64", "id", K.BOOLEAN),  # boolean rule comes before ID
    ],
)
def test_infer_kind_rules(values: list[object], dtype: str, name: str, expected: object) -> None:
    assert t.infer_kind(s(values, dtype), name) == expected


def test_infer_kind_id_by_name() -> None:
    rng = np.random.default_rng(0)
    ids = rng.choice(np.arange(10_000_000, 99_999_999), size=30, replace=False)
    assert t.infer_kind(pd.Series(ids, dtype="Int64"), "row_id") == K.ID
    assert t.infer_kind(pd.Series(ids, dtype="Int64"), "income") == K.NUMERIC  # unique alone: no
    text_ids = pd.Series([f"u{i:04d}" for i in range(60)], dtype="string")
    assert t.infer_kind(text_ids, "user_id") == K.ID
    assert t.infer_kind(text_ids, "username") == K.TEXT


def test_infer_kind_id_by_consecutive_run() -> None:
    run = pd.Series(np.random.default_rng(1).permutation(np.arange(100, 130)), dtype="Int64")
    assert t.infer_kind(run, "n") == K.ID
    assert t.infer_kind(run.iloc[:19], "n") == K.NUMERIC  # fewer than 20 values
    gap = pd.Series([*range(100, 129), 200], dtype="Int64")
    assert t.infer_kind(gap, "n") == K.NUMERIC


def test_infer_kind_id_needs_no_missing_and_all_distinct() -> None:
    with_missing = pd.Series([*range(30), None], dtype="Int64")
    assert t.infer_kind(with_missing, "row_id") == K.NUMERIC
    dup = pd.Series([*range(29), 0], dtype="Int64")
    assert t.infer_kind(dup, "row_id") == K.NUMERIC
    dup_text = pd.Series([*(f"k{i}" for i in range(59)), "k0"], dtype="string")
    assert t.infer_kind(dup_text, "key") == K.TEXT


def test_infer_kind_category_limit() -> None:
    fifty = pd.Series([f"c{i}" for i in range(50)] * 2, dtype="string")
    fifty_one = pd.Series([f"c{i}" for i in range(51)] * 2, dtype="string")
    assert t.infer_kind(fifty, "x") == K.CATEGORICAL
    assert t.infer_kind(fifty_one, "x") == K.TEXT
    assert t.infer_kind(fifty_one, "x", max_categories=60) == K.CATEGORICAL


def test_infer_kind_does_not_modify_input() -> None:
    col = pd.Series([3, 1, 2, None], dtype="Int64")
    before = col.copy()
    t.infer_kind(col, "x")
    pd.testing.assert_series_equal(col, before)
