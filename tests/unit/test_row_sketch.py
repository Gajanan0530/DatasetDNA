"""Contract tests for datasetdna/fingerprint/row_sketch.py (OWNER).

See docs/contracts/row_sketch.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
rs = import_owner_module("datasetdna.fingerprint.row_sketch")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
h = import_owner_module("datasetdna.fingerprint.hashing")
ct = import_owner_module("datasetdna.canonical.types")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"
RATE = rs.RowSampling.RATE
BOTTOM = rs.RowSampling.BOTTOM
U64_MAX = 2**64 - 1


def frame(n: int = 300, seed: int = 7) -> pd.DataFrame:
    """x and name are anchor columns; flag and cat are low-cardinality."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": np.round(rng.uniform(10_000, 99_000, n), 2),
            "name": [f"user {i:04d}" for i in rng.permutation(n)],
            "flag": rng.integers(0, 2, n),
            "cat": rng.choice(["a", "b", "c"], n),
        }
    )


def ref_scores(table) -> list[int | None]:  # type: ignore[no-untyped-def]
    """Each row's score, from the owner's lower-level functions."""
    infos = {c.name: c for c in table.columns}
    anchors = [n for n in table.data.columns if not infos[n].low_cardinality]
    coarse = [rs.anchor_hashes(table.data[n], infos[n].kind, SALT) for n in anchors]
    out: list[int | None] = []
    for i in range(table.n_rows):
        cells = [int(c[i]) for c in coarse if int(c[i]) != h.MISSING_HASH]
        if not cells:
            out.append(None)
            continue
        mixed = cs.mix64(np.array(cells, dtype=np.uint64) ^ np.uint64(rs.ROW_SEED))
        out.append(int(mixed.min()))
    return out


# ----------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert rs.ROW_SEED == 0x243F6A8885A308D3
    assert rs.ANCHOR_SIG_FIGS == 2
    assert rs.DEFAULT_ROW_RATE == 1 / 16
    assert rs.DEFAULT_MAX_ROWS == 256
    assert rs.ROW_SKETCH_OVERHEAD_BYTES == 64
    assert rs.NO_THRESHOLD == -1
    assert rs.RowSampling.RATE == "rate" and rs.RowSampling.BOTTOM == "bottom"


# ----------------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (12345.0, 12000.0),
        (12500.0, 13000.0),
        (-12345.0, -12000.0),
        (0.012345, 0.012),
        (7.0, 7.0),
        (99.5, 100.0),
        (3.14159, 3.1),
        (1234567.0, 1200000.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (1000.0, 1000.0),
        (999.0, 1000.0),
        (0.001, 0.001),
        (5e-324, 5e-324),  # the step underflows to 0.0
    ],
)
def test_anchor_value(x: float, expected: float) -> None:
    got = rs.anchor_value(x)
    assert got == expected and repr(got) == repr(expected)


def test_rate_threshold() -> None:
    assert rs.rate_threshold(1 / 16) == 2**60
    assert rs.rate_threshold(0.5) == 2**63
    assert rs.rate_threshold(1.0) == U64_MAX
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            rs.rate_threshold(bad)


def test_anchor_hashes_numeric_and_text() -> None:
    num = pd.Series([12345, None, 12500], dtype="Int64", index=[5, 6, 7])
    out = rs.anchor_hashes(num, ct.ColumnKind.NUMERIC, SALT)
    assert out.dtype == np.uint64
    assert out.tolist() == [
        h.hash_value(12000.0, SALT),
        h.MISSING_HASH,
        h.hash_value(13000.0, SALT),
    ]
    txt = pd.Series(["Paris", None], dtype="string")
    np.testing.assert_array_equal(
        rs.anchor_hashes(txt, ct.ColumnKind.CATEGORICAL, SALT), h.hash_column(txt, SALT)
    )
    flags = pd.Series([True, None], dtype="boolean")
    np.testing.assert_array_equal(
        rs.anchor_hashes(flags, ct.ColumnKind.BOOLEAN, SALT), h.hash_column(flags, SALT)
    )


# ----------------------------------------------------------------------------- sketch_rows


def test_sketch_rows_keeps_all_when_cap_is_large() -> None:
    table = canon.canonicalize(frame())
    sk = rs.sketch_rows(table, salt=SALT, max_rows=10_000)
    assert sk.sampling == BOTTOM
    assert sk.columns == ("x", "name", "flag", "cat")
    assert sk.anchor_columns == ("x", "name")
    assert sk.n_rows == 300 and sk.n_scored == 300
    assert sk.threshold == U64_MAX and len(sk.rows) == 300
    infos = {c.name: c for c in table.columns}
    exact = [h.hash_column(table.data[c], SALT) for c in sk.columns]
    coarse = [rs.anchor_hashes(table.data[c], infos[c].kind, SALT) for c in sk.columns]
    scores = ref_scores(table)
    expected = sorted(
        (
            scores[i],
            tuple(int(e[i]) for e in exact),
            tuple(int(c[i]) for c in coarse),
        )
        for i in range(300)
    )
    got = [(r.score, r.exact, r.coarse) for r in sk.rows]
    assert got == expected
    assert all(type(r.score) is int for r in sk.rows)


def test_rows_without_anchor_cells_are_never_kept() -> None:
    df = frame(100)
    df.loc[:9, ["x", "name"]] = None
    table = canon.canonicalize(df)
    sk = rs.sketch_rows(table, salt=SALT, max_rows=10_000)
    assert sk.n_scored == 90 and len(sk.rows) == 90


def test_max_rows_cut_uses_one_below_the_first_score_that_does_not_fit() -> None:
    table = canon.canonicalize(frame())
    sk = rs.sketch_rows(table, salt=SALT, max_rows=50)
    s = sorted(x for x in ref_scores(table) if x is not None)
    assert sk.threshold == s[50] - 1
    assert len(sk.rows) == sum(1 for x in s if x <= sk.threshold) <= 50


def test_ties_are_never_split() -> None:
    # One anchor column with 60 two-digit values, each in 5 rows. Two significant
    # figures keep them distinct, so scores come in tied groups of exactly 5.
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "x": np.repeat(np.arange(10, 70), 5)[rng.permutation(300)],
            "flag": rng.integers(0, 2, 300),
        }
    )
    table = canon.canonicalize(df)
    assert [c.low_cardinality for c in table.columns] == [False, True]
    for cap in (1, 4, 7, 12, 23):
        sk = rs.sketch_rows(table, salt=SALT, max_rows=cap)
        assert len(sk.rows) % 5 == 0 and len(sk.rows) <= cap
        assert all(r.score <= sk.threshold for r in sk.rows)


def test_rate_sampling() -> None:
    table = canon.canonicalize(frame())
    sk = rs.sketch_rows(table, salt=SALT, sampling=RATE, rate=0.25, max_rows=10_000)
    assert sk.sampling == RATE and sk.threshold == rs.rate_threshold(0.25)
    expected = sum(1 for x in ref_scores(table) if x is not None and x <= sk.threshold)
    assert len(sk.rows) == expected and 0 < expected < 300
    capped = rs.sketch_rows(table, salt=SALT, sampling=RATE, rate=1.0, max_rows=10)
    bottom = rs.sketch_rows(table, salt=SALT, sampling=BOTTOM, max_rows=10)
    assert capped.threshold == bottom.threshold and capped.rows == bottom.rows


def test_max_rows_zero() -> None:
    sk = rs.sketch_rows(canon.canonicalize(frame()), salt=SALT, max_rows=0)
    assert sk.threshold == rs.NO_THRESHOLD and sk.rows == ()
    assert sk.size_bytes() == rs.ROW_SKETCH_OVERHEAD_BYTES


def test_sketch_rows_errors() -> None:
    table = canon.canonicalize(frame())
    for kwargs in ({"max_rows": -1}, {"rate": 0.0}, {"rate": 1.5}):
        with pytest.raises(ValueError):
            rs.sketch_rows(table, salt=SALT, **kwargs)


def test_size_bytes_and_frozen() -> None:
    sk = rs.sketch_rows(canon.canonicalize(frame()), salt=SALT, max_rows=40)
    assert sk.size_bytes() == rs.ROW_SKETCH_OVERHEAD_BYTES + len(sk.rows) * (8 + 16 * 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sk.threshold = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        sk.rows[0].score = 0


def test_salt_and_one_way() -> None:
    table = canon.canonicalize(frame())
    a = rs.sketch_rows(table, salt=SALT, max_rows=10_000)
    b = rs.sketch_rows(table, salt=SALT + "x", max_rows=10_000)
    assert {r.exact for r in a.rows}.isdisjoint({r.exact for r in b.rows})
    dump = repr(a)
    for raw in ("user 0001", "user 0299"):
        assert raw not in dump


# ----------------------------------------------------------------------------- estimator

ALL = {"x": "x", "name": "name", "flag": "flag", "cat": "cat"}


def test_row_subset_is_fully_contained() -> None:
    df = frame()
    parent = rs.sketch_rows(canon.canonicalize(df), salt=SALT)
    child_df = df.sample(120, random_state=3).reset_index(drop=True)
    child = rs.sketch_rows(canon.canonicalize(child_df), salt=SALT)
    assert len(child.rows) > 0
    assert rs.estimate_row_containment(child, parent, ALL) == 1.0


def test_dropped_and_renamed_columns_still_match() -> None:
    df = frame()
    parent = rs.sketch_rows(canon.canonicalize(df), salt=SALT)
    child_df = (
        df.sample(150, random_state=4)[["cat", "x"]]
        .rename(columns={"x": "value"})
        .reset_index(drop=True)
    )
    child = rs.sketch_rows(canon.canonicalize(child_df), salt=SALT)
    assert child.anchor_columns == ("value",)
    assert rs.estimate_row_containment(child, parent, {"value": "x", "cat": "cat"}) == 1.0


def test_unrelated_rows_are_not_found() -> None:
    parent = rs.sketch_rows(canon.canonicalize(frame(seed=1)), salt=SALT)
    other = rs.sketch_rows(canon.canonicalize(frame(seed=2)), salt=SALT)
    assert rs.estimate_row_containment(other, parent, ALL) < 0.05


def test_coarse_columns_survive_rounding() -> None:
    df = frame()
    parent = rs.sketch_rows(canon.canonicalize(df), salt=SALT)
    child_df = df.sample(150, random_state=5).reset_index(drop=True)
    child_df["x"] = [h.round_to_step(v, 1000.0) for v in child_df["x"]]
    child = rs.sketch_rows(canon.canonicalize(child_df), salt=SALT)
    assert rs.estimate_row_containment(child, parent, ALL, coarse=["x"]) == 1.0
    assert rs.estimate_row_containment(child, parent, ALL) < 0.05


def test_estimator_cuts_both_at_the_smaller_threshold() -> None:
    table = canon.canonicalize(frame())
    child = rs.sketch_rows(table, salt=SALT, max_rows=10_000)  # keeps all 300 rows
    parent = rs.sketch_rows(table, salt=SALT, max_rows=20)
    assert rs.estimate_row_containment(child, parent, ALL) == 1.0


def test_empty_child_sample_gives_zero() -> None:
    table = canon.canonicalize(frame())
    child = rs.sketch_rows(table, salt=SALT, max_rows=0)
    parent = rs.sketch_rows(table, salt=SALT)
    assert rs.estimate_row_containment(child, parent, ALL) == 0.0


def test_estimator_errors() -> None:
    sk = rs.sketch_rows(canon.canonicalize(frame()), salt=SALT)
    bad_calls = [
        ({}, ()),
        ({"nope": "x"}, ()),
        ({"x": "nope"}, ()),
        ({"x": "x"}, ("name",)),
    ]
    for column_map, coarse in bad_calls:
        with pytest.raises(ValueError):
            rs.estimate_row_containment(sk, sk, column_map, coarse)


def test_estimate_is_a_float_in_range() -> None:
    a = rs.sketch_rows(canon.canonicalize(frame(seed=1)), salt=SALT)
    b = rs.sketch_rows(canon.canonicalize(frame(seed=1).head(200)), salt=SALT)
    v = rs.estimate_row_containment(a, b, ALL)
    assert isinstance(v, float) and 0.0 <= v <= 1.0


# ----------------------------------------------------------------------------- golden example


def test_golden_rows() -> None:
    g = build_golden()
    sk = {t: rs.sketch_rows(canon.canonicalize(g.tables[t]), salt=SALT) for t in "ABC"}
    shared = {"age": "age", "income": "income", "bought": "bought"}
    b_in_a = rs.estimate_row_containment(sk["B"], sk["A"], shared, coarse=["income"])
    c_in_a = rs.estimate_row_containment(sk["C"], sk["A"], shared, coarse=["income"])
    assert b_in_a >= 0.9
    assert c_in_a < 0.2


# ----- hashing v1.2: tiny (subnormal) values -----------------------------------------


@pytest.mark.parametrize("x", [1e-308, -2e-310, 5e-320, 2.2250738585072014e-308])
def test_anchor_value_of_a_tiny_number_is_finite(x: float) -> None:
    out = rs.anchor_value(x)
    assert np.isfinite(out)
    assert out == pytest.approx(x, rel=0.05, abs=5e-324)  # 2 significant figures


def test_anchor_hashes_accept_tiny_numbers() -> None:
    values = pd.Series([1e-308, 2e-310, 0.5, np.nan, 5e-320])
    out = rs.anchor_hashes(values, ct.ColumnKind.NUMERIC, SALT)
    assert out.shape == (5,)
    assert out[3] == 0 and (np.delete(out, 3) != 0).all()


def test_a_table_with_a_tiny_number_can_be_sketched() -> None:
    import datasetdna.fingerprint.table_sketch as ts

    df = pd.DataFrame({"id": np.arange(50), "v": [1e-309 * (i + 1) for i in range(50)]})
    ts.sketch_table(canon.canonicalize(df), salt=SALT)
