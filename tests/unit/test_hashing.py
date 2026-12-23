"""Contract tests for datasetdna/fingerprint/hashing.py (OWNER). See docs/contracts/hashing.md.

Skipped until the owner creates the module (`make test-owner` runs them strictly).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
h = import_owner_module("datasetdna.fingerprint.hashing")

SALT = "datasetdna-test-salt"

# Computed once with hashlib, following contract section 3. Never edit these numbers:
# if one changes, every stored fingerprint is invalid.
KNOWN_ANSWERS: list[tuple[object, int]] = [
    (1, 4060434135019255615),
    (0, 15333054410961490943),
    (0.1, 5431736847859920638),
    (-2.5, 12503956883312776176),
    (1e16, 6728886233717297514),
    ("Paris", 16247604486831716562),
    ("東京", 8659241017234899269),
    ("", 11200650183837381718),
    (True, 16133743528330320157),
    (False, 16746606957071006221),
]


def ref(data: bytes, salt: str = SALT) -> int:
    v = int.from_bytes(hashlib.blake2b(data, digest_size=8, key=salt.encode()).digest(), "big")
    return v or 1


# ----------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert h.DIGEST_BYTES == 8
    assert h.MISSING_HASH == 0
    assert h.STEP_MULTIPLIERS == (1, 2, 5)
    assert h.DEFAULT_MAX_LEVELS == 12


# ----------------------------------------------------------------------------- hash_bytes


def test_hash_bytes_matches_blake2b() -> None:
    for data in (b"", b"n:1", "s:é".encode(), b"\x00" * 100):
        assert h.hash_bytes(data, SALT) == ref(data)


def test_hash_bytes_range_and_type() -> None:
    v = h.hash_bytes(b"n:1", SALT)
    assert isinstance(v, int) and 1 <= v < 2**64


def test_hash_bytes_salt_rules() -> None:
    assert h.hash_bytes(b"x", "a") != h.hash_bytes(b"x", "b")
    assert h.hash_bytes(b"x", "s" * 64) == ref(b"x", "s" * 64)
    with pytest.raises(ValueError):
        h.hash_bytes(b"x", "")
    with pytest.raises(ValueError):
        h.hash_bytes(b"x", "s" * 65)
    with pytest.raises(ValueError):
        h.hash_bytes(b"x", "é" * 33)  # 66 bytes in UTF-8


def test_salted_differs_from_unsalted() -> None:
    unsalted = int.from_bytes(hashlib.blake2b(b"n:1", digest_size=8).digest(), "big")
    assert h.hash_bytes(b"n:1", SALT) != unsalted


# ----------------------------------------------------------------------------- number_text


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1, "1"),
        (1.0, "1"),
        (np.int64(1), "1"),
        (np.float64(1.0), "1"),
        (-3, "-3"),
        (0, "0"),
        (-0.0, "0"),
        (0.1, "0.1"),
        (-2.5, "-2.5"),
        (1 / 3, "0.3333333333333333"),
        (2**53 - 1, "9007199254740991"),
        (float(2**53), "9007199254740992.0"),
        (2**53, "9007199254740992"),  # v1.1: integers never go through float
        (2**53 + 1, "9007199254740993"),
        (np.int64(2**53 + 1), "9007199254740993"),
        (-(2**53) - 1, "-9007199254740993"),
        (np.int64(10**18), "1000000000000000000"),
        (np.uint64(2**64 - 1), "18446744073709551615"),
        (10**30, "1" + "0" * 30),
        (1e18, "1e+18"),
        (1e16, "1e+16"),
        (1.5e-07, "1.5e-07"),
        (123456.789, "123456.789"),
    ],
)
def test_number_text(value: object, text: str) -> None:
    assert h.number_text(value) == text


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_number_text_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError):
        h.number_text(bad)


def test_large_integers_stay_distinct() -> None:
    # v1.1: 2**53 and 2**53 + 1 are the same float, but different integers.
    assert h.hash_value(2**53, SALT) != h.hash_value(2**53 + 1, SALT)
    assert h.encode_value(np.int64(2**53 + 1)) == b"n:9007199254740993"
    ids = pd.Series(np.arange(10**18, 10**18 + 1000, dtype=np.int64)).astype("Int64")
    assert len(set(h.hash_column(ids, SALT).tolist())) == 1000


def test_large_integer_column_hashes_match_values() -> None:
    col = pd.Series([2**60 + 1, None, 2**60 + 3], dtype="Int64")
    out = h.hash_column(col, SALT)
    assert out[0] == h.hash_value(2**60 + 1, SALT)
    assert out[2] == h.hash_value(2**60 + 3, SALT)
    assert out[1] == h.MISSING_HASH


# ----------------------------------------------------------------------------- encode_value


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        (True, b"b:1"),
        (False, b"b:0"),
        (np.True_, b"b:1"),
        (np.False_, b"b:0"),
        (1, b"n:1"),
        (1.0, b"n:1"),
        (np.int64(-7), b"n:-7"),
        (0.25, b"n:0.25"),
        ("1", b"s:1"),
        ("é", "s:é".encode()),
        ("", b"s:"),
    ],
)
def test_encode_value(value: object, encoded: bytes) -> None:
    assert h.encode_value(value) == encoded


@pytest.mark.parametrize("missing", [None, pd.NA, float("nan"), np.nan])
def test_encode_value_rejects_missing(missing: object) -> None:
    with pytest.raises(ValueError):
        h.encode_value(missing)


@pytest.mark.parametrize("other", [b"bytes", [1], pd.Timestamp("2020-01-01"), object()])
def test_encode_value_rejects_other_types(other: object) -> None:
    with pytest.raises(TypeError):
        h.encode_value(other)


def test_encode_value_does_not_renormalize_text() -> None:
    assert h.encode_value("e\u0301") == "s:e\u0301".encode()


# ----------------------------------------------------------------------------- hash_value


@pytest.mark.parametrize(("value", "expected"), KNOWN_ANSWERS)
def test_known_answers(value: object, expected: int) -> None:
    assert h.hash_value(value, SALT) == expected


def test_hash_value_representation_free_and_types_apart() -> None:
    one = h.hash_value(1, SALT)
    assert one == h.hash_value(1.0, SALT) == h.hash_value(np.int64(1), SALT)
    assert len({one, h.hash_value("1", SALT), h.hash_value(True, SALT)}) == 3
    assert h.hash_value(-0.0, SALT) == h.hash_value(0, SALT)


def test_salt_changes_every_hash() -> None:
    values = [1, 0.5, "Paris", True, -3]
    a = [h.hash_value(v, SALT) for v in values]
    b = [h.hash_value(v, SALT + "x") for v in values]
    assert all(x != y for x, y in zip(a, b, strict=True))


# ----------------------------------------------------------------------------- rounding


@pytest.mark.parametrize(
    ("step", "decimals"),
    [(0.1, 1), (0.02, 2), (500.0, 0), (1.0, 0), (1e-05, 5), (2.5e-07, 8), (1e16, 0), (0.25, 2)],
)
def test_step_decimals(step: float, decimals: int) -> None:
    assert h.step_decimals(step) == decimals


@pytest.mark.parametrize(
    ("x", "step", "expected"),
    [
        (12345.0, 1000.0, 12000.0),
        (12500.0, 1000.0, 13000.0),
        (-12500.0, 1000.0, -13000.0),
        (12345.0, 500.0, 12500.0),
        (0.3, 0.1, 0.3),
        (0.36, 0.1, 0.4),
        (1.005, 0.01, 1.0),  # 1.005 is stored just below 1.005
        (7.0, 2.0, 8.0),
        (-1.0, 2.0, -2.0),
        (3.14159, 0.05, 3.15),
    ],
)
def test_round_to_step(x: float, step: float, expected: float) -> None:
    assert h.round_to_step(x, step) == expected


def test_round_to_step_clean_decimals_and_no_negative_zero() -> None:
    assert repr(h.round_to_step(0.3, 0.1)) == "0.3"
    assert repr(h.round_to_step(2.675, 0.01)) in ("2.67", "2.68")
    z = h.round_to_step(-0.04, 0.1)
    assert z == 0.0 and not np.signbit(z)


@pytest.mark.parametrize(("x", "step"), [(1.0, 0.0), (1.0, -1.0), (1.0, float("nan"))])
def test_round_to_step_bad_step(x: float, step: float) -> None:
    with pytest.raises(ValueError):
        h.round_to_step(x, step)


@pytest.mark.parametrize("x", [float("nan"), float("inf")])
def test_round_to_step_bad_value(x: float) -> None:
    with pytest.raises(ValueError):
        h.round_to_step(x, 1.0)


def test_round_to_step_agrees_with_benchmark_round_numeric() -> None:
    m = import_owner_module("benchmark.mutations")
    rng = np.random.default_rng(5)
    values = np.concatenate(
        [rng.normal(0, 1000, 300), rng.uniform(-1, 1, 300), np.arange(-20, 20) * 0.05]
    )
    df = pd.DataFrame({"x": values})
    for step in (0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 100.0, 500.0, 1000.0):
        child = m.round_numeric(df, np.random.default_rng(0), column="x", step=step).child
        expected = child["x"].to_numpy(dtype=np.float64)
        got = np.array([h.round_to_step(float(v), step) for v in values])
        np.testing.assert_array_equal(got, expected, err_msg=f"step={step}")


# ----------------------------------------------------------------------------- ladder


@pytest.mark.parametrize(
    ("decimals", "max_abs", "max_levels", "expected"),
    [
        (0, 1234.0, 12, (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)),
        (2, 3.0, 12, (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)),
        (0, 1.0, 12, ()),
        (0, 0.0, 12, ()),
        (
            0,
            400_000.0,
            12,
            (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0),
        ),
        (0, 400_000.0, 3, (2.0, 5.0, 10.0)),
        (0, 400_000.0, 0, ()),
        (1, 0.5, 12, (0.2, 0.5)),
        (0, 2.0, 12, (2.0,)),  # max_abs is inclusive
    ],
)
def test_resolution_ladder(
    decimals: int, max_abs: float, max_levels: int, expected: tuple[float, ...]
) -> None:
    got = h.resolution_ladder(decimals, max_abs, max_levels)
    assert isinstance(got, tuple)
    assert got == expected
    assert all(repr(s) == repr(float(f"{s!r}")) for s in got)


def test_resolution_ladder_default_cap() -> None:
    assert len(h.resolution_ladder(0, 1e12)) == 12


@pytest.mark.parametrize(
    ("decimals", "max_abs", "max_levels"),
    [(-1, 10.0, 12), (0, -1.0, 12), (0, float("nan"), 12), (0, float("inf"), 12), (0, 10.0, -1)],
)
def test_resolution_ladder_errors(decimals: int, max_abs: float, max_levels: int) -> None:
    with pytest.raises(ValueError):
        h.resolution_ladder(decimals, max_abs, max_levels)


def test_resolution_ladder_values_are_exact_decimal_steps() -> None:
    for s in h.resolution_ladder(6, 1e6, 40):
        assert s == float(f"{s:.6g}")


# ----------------------------------------------------------------------------- columns


def test_hash_column_basic() -> None:
    col = pd.Series([1, None, 3, 1], dtype="Int64", index=[9, 8, 7, 6])
    out = h.hash_column(col, SALT)
    assert isinstance(out, np.ndarray) and out.dtype == np.uint64 and len(out) == 4
    assert out[1] == h.MISSING_HASH
    assert out[0] == out[3] == h.hash_value(1, SALT)
    assert out[2] == h.hash_value(3, SALT)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([1.5, np.nan, -2.0], "float64"),
        (["Paris", None, "東京"], "string"),
        ([True, None, False], "boolean"),
        ([10, None, 20], "Int64"),
    ],
)
def test_hash_column_each_dtype(values: list[object], dtype: str) -> None:
    col = pd.Series(values, dtype=dtype)
    out = h.hash_column(col, SALT)
    assert out[1] == h.MISSING_HASH
    assert out[0] == h.hash_value(col.iloc[0], SALT) and out[0] != 0
    assert out[2] == h.hash_value(col.iloc[2], SALT) and out[2] != 0


def test_hash_column_int_and_float_agree() -> None:
    a = h.hash_column(pd.Series([1, 2, None], dtype="Int64"), SALT)
    b = h.hash_column(pd.Series([1.0, 2.0, np.nan]), SALT)
    np.testing.assert_array_equal(a, b)


def test_hash_column_empty() -> None:
    out = h.hash_column(pd.Series([], dtype="float64"), SALT)
    assert out.dtype == np.uint64 and len(out) == 0


def test_hash_column_rounded() -> None:
    col = pd.Series([12345.0, np.nan, 12500.0, -12500.0])
    out = h.hash_column_rounded(col, 1000.0, SALT)
    assert out.dtype == np.uint64 and out[1] == h.MISSING_HASH
    assert out[0] == h.hash_value(12000, SALT)
    assert out[2] == h.hash_value(13000, SALT)
    assert out[3] == h.hash_value(-13000, SALT)


def test_hash_column_rounded_comparable_with_plain() -> None:
    parent = pd.Series([0.12, 0.27, 0.31, np.nan])
    child = pd.Series([0.1, 0.3, 0.3])  # parent rounded to 0.1 by someone else
    rounded = set(h.hash_column_rounded(parent, 0.1, SALT).tolist()) - {h.MISSING_HASH}
    assert set(h.hash_column(child, SALT).tolist()) <= rounded


@pytest.mark.parametrize(
    "col",
    [pd.Series(["a"], dtype="string"), pd.Series([True], dtype="boolean")],
)
def test_hash_column_rounded_rejects_non_numeric(col: pd.Series) -> None:
    with pytest.raises(TypeError):
        h.hash_column_rounded(col, 1.0, SALT)


# ----------------------------------------------------------------------------- golden example


def test_golden_rounded_children_match_parent() -> None:
    g = build_golden()
    a_income = pd.Series(g.tables["A"]["income"], dtype="Int64")
    b_income = pd.Series(g.tables["B"]["income"], dtype="Int64")
    d_income = pd.Series(g.tables["D"]["income"], dtype="Int64")
    ladder = h.resolution_ladder(0, float(a_income.abs().max()))
    assert 500.0 in ladder and 1000.0 in ladder
    a_1000 = set(h.hash_column_rounded(a_income, 1000.0, SALT).tolist())
    a_500 = set(h.hash_column_rounded(a_income, 500.0, SALT).tolist())
    assert set(h.hash_column(b_income, SALT).tolist()) <= a_1000
    assert set(h.hash_column(d_income, SALT).tolist()) <= a_500
    # The exact values barely overlap: rounding is what makes them match.
    exact_a = set(h.hash_column(a_income, SALT).tolist())
    b_exact = set(h.hash_column(b_income, SALT).tolist())
    assert len(b_exact & exact_a) < 0.2 * len(b_exact)


# ----- v1.2: tiny (subnormal) values must not give NaN -----------------------------

TINY = [1e-308, -1e-308, 2e-310, 5e-320, -3.3e-315, 2.2250738585072014e-308]


@pytest.mark.parametrize("x", TINY)
@pytest.mark.parametrize("step", [1e-310, 1e-312, 1e-320, 5e-324, 2e-309])
def test_round_to_step_tiny_is_finite_close_and_idempotent(x: float, step: float) -> None:
    out = h.round_to_step(x, step)
    assert math.isfinite(out)
    assert abs(out - x) <= step / 2 + abs(x) * 1e-12 + 5e-324
    assert h.round_to_step(out, step) == out


def test_round_to_step_tiny_value_normal_step_unchanged() -> None:
    # Normal steps were never broken: a tiny value just rounds to zero.
    assert h.round_to_step(1e-310, 0.01) == 0.0
    assert h.round_to_step(1e-305, 1e-307) == pytest.approx(1e-305)
