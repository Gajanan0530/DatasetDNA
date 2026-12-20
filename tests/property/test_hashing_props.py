"""Property tests for salted hashing (OWNER): invariants 2-8 of contracts/hashing.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
h = import_owner_module("datasetdna.fingerprint.hashing")

SALT = "datasetdna-test-salt"
finite = st.floats(allow_nan=False, allow_infinity=False, width=64)
moderate = st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False)
steps = st.sampled_from([0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 500.0, 1000.0])


@given(finite)
def test_number_text_round_trip(x: float) -> None:
    text = h.number_text(x)
    assert h.number_text(float(text)) == text


@given(st.integers(min_value=-(2**53) + 1, max_value=2**53 - 1))
def test_int_and_float_hash_alike(n: int) -> None:
    assert h.hash_value(n, SALT) == h.hash_value(float(n), SALT)


@given(st.integers(min_value=-(2**70), max_value=2**70), st.integers(min_value=1, max_value=10**6))
def test_distinct_integers_distinct_encodings(n: int, gap: int) -> None:
    # Invariant 11 (v1.1): no two integers share an encoding, however large.
    assert h.encode_value(n) != h.encode_value(n + gap)
    assert h.number_text(n) == str(n)


@given(st.one_of(finite, st.text(), st.booleans(), st.integers(-(10**6), 10**6)))
def test_hash_never_missing_and_deterministic(v: object) -> None:
    a = h.hash_value(v, SALT)
    assert a != h.MISSING_HASH and 0 < a < 2**64
    assert a == h.hash_value(v, SALT)


@given(moderate, steps)
def test_rounding_idempotent(x: float, step: float) -> None:
    once = h.round_to_step(x, step)
    assert h.round_to_step(once, step) == once


@given(moderate, steps)
def test_rounded_value_is_a_clean_multiple(x: float, step: float) -> None:
    r = h.round_to_step(x, step)
    assert abs(r - x) <= step / 2 + 1e-9 * max(1.0, abs(x))
    assert r == round(r, h.step_decimals(step))


@given(
    st.lists(st.one_of(moderate, st.just(float("nan"))), min_size=0, max_size=30),
    st.randoms(use_true_random=False),
)
def test_column_hash_row_order_free(vals: list[float], rnd: object) -> None:
    col = pd.Series(np.round(np.array(vals, dtype=np.float64), 2))
    perm = list(range(len(col)))
    rnd.shuffle(perm)  # type: ignore[attr-defined]
    base = h.hash_column(col, SALT)
    shuffled = h.hash_column(col.iloc[perm], SALT)
    np.testing.assert_array_equal(shuffled, base[perm])
    assert ((base == h.MISSING_HASH) == col.isna().to_numpy()).all()


@given(st.lists(moderate, min_size=1, max_size=30), steps)
def test_rounded_column_matches_value_hashes(vals: list[float], step: float) -> None:
    col = pd.Series(vals, dtype="float64")
    out = h.hash_column_rounded(col, step, SALT)
    expected = [h.hash_value(h.round_to_step(v, step), SALT) for v in vals]
    assert out.tolist() == expected


@given(st.integers(0, 6), st.floats(min_value=0.0, max_value=1e9), st.integers(0, 20))
def test_ladder_shape(decimals: int, max_abs: float, max_levels: int) -> None:
    ladder = h.resolution_ladder(decimals, max_abs, max_levels)
    assert len(ladder) <= max_levels
    assert list(ladder) == sorted(set(ladder))
    assert all(10.0 ** (-decimals) < s <= max_abs for s in ladder)
