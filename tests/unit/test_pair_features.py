"""Unit tests for datasetdna/features/pair_features.py (OWNER).

See docs/contracts/pair_features.md.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module
from tests.pair_feature_helpers import (
    EXPECTED_GROUPS,
    EXPECTED_NAMES,
    aligned,
    named,
    rows,
    tbl,
)
from tests.transform_helpers import BASE_Q, num

pytestmark = pytest.mark.owner_pending
pf = import_owner_module("datasetdna.features.pair_features")
tr = import_owner_module("datasetdna.align.transforms")
canon = import_owner_module("datasetdna.canonical.canonicalize")
settings_mod = import_owner_module("datasetdna.fingerprint.settings")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")

W = math.log1p


def feats(a: Any, b: Any) -> dict[str, float]:
    ab, ba = aligned(a, b)
    return dict(pf.pair_features(a, b, ab, ba))


def isnan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


# --------------------------------------------------------------------------- constants


def test_feature_names_and_groups() -> None:
    assert tuple(pf.FEATURE_NAMES) == EXPECTED_NAMES
    assert len(pf.FEATURE_NAMES) == 51
    assert dict(pf.FEATURE_GROUPS) == EXPECTED_GROUPS
    assert tuple(pf.GROUPS) == ("value", "alignment", "rows", "shape", "names")
    assert set(pf.VALUE_KINDS) == {
        tr.TransformKind.EXACT,
        tr.TransformKind.ROUNDED,
        tr.TransformKind.BINNED,
    }


def test_output_keys_order_and_types() -> None:
    a = tbl(named("x", range(1, 101)), named("y", range(500, 520)))
    b = tbl(named("x", range(1, 61)))
    out = pf.pair_features(a, b, *aligned(a, b))
    assert list(out) == list(EXPECTED_NAMES)
    for name, value in out.items():
        assert type(value) is float, name
        assert not math.isinf(value), name


# --------------------------------------------------------------------------- hand cases

# Parent a: x (100 values), gone (11 values). Child b: x (same 100 values), extra (51 new).
X = named("x", range(1, 101))
GONE = named("gone", range(2000, 2011))
EXTRA = named("extra", range(1000, 1051))


def test_shares_are_weighted_by_log_distinct() -> None:
    out = feats(tbl(X, GONE), tbl(X, EXTRA))
    wx, we, wg = W(100), W(51), W(11)
    assert out["ab_share_exact"] == pytest.approx(wx / (wx + we))
    assert out["ab_share_new"] == pytest.approx(we / (wx + we))
    assert out["ab_share_dropped"] == pytest.approx(wg / (wx + wg))
    assert out["ab_value_cover"] == pytest.approx(wx / (wx + we))
    for kind in ("rounded", "binned", "recoded", "scaled"):
        assert out[f"ab_share_{kind}"] == 0.0
    shares = [out[f"ab_share_{k}"] for k in ("exact", "rounded", "binned", "recoded", "scaled")]
    assert sum(shares) + out["ab_share_new"] == pytest.approx(1.0)


def test_containment_and_score_summaries() -> None:
    out = feats(tbl(X, GONE), tbl(X, EXTRA))
    assert out["ab_containment_wmean"] == pytest.approx(1.0)
    assert out["ab_containment_min"] == pytest.approx(1.0)
    assert out["ab_containment_max"] == pytest.approx(1.0)
    assert out["ab_score_wmean"] == pytest.approx(1.0)
    assert out["ab_name_match"] == pytest.approx(1.0)


def test_containment_is_asymmetric_for_a_value_subset() -> None:
    # Child x holds 60 of the parent's 100 values.
    a = tbl(named("x", range(1, 101)))
    b = tbl(named("x", range(1, 61)))
    out = feats(a, b)
    assert out["ab_containment_wmean"] == pytest.approx(1.0)
    assert out["ba_containment_wmean"] == pytest.approx(0.6)
    assert out["diff_containment_wmean"] == pytest.approx(0.4)
    assert out["ab_distinct_ratio_wmean"] == pytest.approx(0.6)
    assert out["ba_distinct_ratio_wmean"] == pytest.approx(100 / 60)


def test_weighted_mean_over_pairs_uses_child_weights() -> None:
    a = tbl(named("x", range(1, 101)), named("y", range(300, 340)))
    b = tbl(named("x", range(1, 81)), named("y", range(300, 324)))
    out = feats(a, b)
    assert out["ab_containment_wmean"] == pytest.approx(1.0)
    # ba: a's columns are the children. x: 80 of 100 values (0.8), y: 24 of 40 (0.6).
    assert out["ba_containment_wmean"] == pytest.approx(
        (W(100) * 0.8 + W(40) * 0.6) / (W(100) + W(40))
    )
    assert out["ba_containment_min"] == pytest.approx(0.6)
    assert out["ba_containment_max"] == pytest.approx(0.8)


def test_shape_only_pair_counts_as_scaled_not_value_cover() -> None:
    # Disjoint values, same shape scaled by 2: the matcher pairs them as SCALED.
    a = tbl(num(range(1, 101), name="m", decimals=2))
    b = tbl(num(range(500, 600), name="m", decimals=2, quantiles=[2 * q for q in BASE_Q]))
    ab, ba = aligned(a, b)
    assert [p.transform.kind for p in ab.pairs] == [tr.TransformKind.SCALED]
    out = pf.pair_features(a, b, ab, ba)
    assert out["ab_share_scaled"] == pytest.approx(1.0)
    assert out["ab_value_cover"] == 0.0
    assert out["ab_containment_wmean"] == pytest.approx(0.0)
    assert out["ab_score_wmean"] == pytest.approx(ab.pairs[0].score)
    assert out["ab_score_wmean"] > 0.5


def test_null_gap_and_decimal_loss() -> None:
    a = tbl(named("x", range(1, 101), null_rate=0.1, decimals=3))
    b = tbl(named("x", range(1, 101), null_rate=0.25, decimals=1))
    out = feats(a, b)
    assert out["ab_null_gap_wmean"] == pytest.approx(0.15)
    assert out["ba_null_gap_wmean"] == pytest.approx(-0.15)
    assert out["ab_decimal_loss_wmean"] == pytest.approx(2.0)
    assert out["ba_decimal_loss_wmean"] == pytest.approx(-2.0)
    assert out["diff_decimal_loss_wmean"] == pytest.approx(4.0)


def test_decimal_loss_is_nan_without_decimals() -> None:
    a = tbl(named("x", range(1, 101), decimals=None))
    b = tbl(named("x", range(1, 101), decimals=None))
    out = feats(a, b)
    assert isnan(out["ab_decimal_loss_wmean"])
    assert isnan(out["diff_decimal_loss_wmean"])


def test_shape_features() -> None:
    a = tbl(X, GONE, n_rows=1000)
    b = tbl(X, n_rows=250)
    out = feats(a, b)
    assert out["ab_row_ratio"] == pytest.approx(0.25)
    assert out["ba_row_ratio"] == pytest.approx(4.0)
    assert out["diff_row_ratio"] == pytest.approx(0.25 - 4.0)
    assert out["ab_col_ratio"] == pytest.approx(0.5)
    assert out["ba_col_ratio"] == pytest.approx(2.0)
    assert out["log_rows_min"] == pytest.approx(math.log1p(250))
    assert out["log_rows_max"] == pytest.approx(math.log1p(1000))
    assert out["n_cols_min"] == 1.0
    assert out["n_cols_max"] == 2.0


def test_name_features() -> None:
    a = tbl(named("x", range(1, 101)), named("y", range(300, 340)), named("z", range(600, 610)))
    # b's "renamed" holds y's values under another name; "w" is new.
    b = tbl(
        named("x", range(1, 101)), named("renamed", range(300, 340)), named("w", range(900, 950))
    )
    out = feats(a, b)
    assert out["name_jaccard"] == pytest.approx(1 / 5)
    assert out["ab_name_match"] == pytest.approx(W(100) / (W(100) + W(40)))


def test_row_containment_both_ways() -> None:
    a = tbl(
        named("x", range(1, 101)),
        row_sketch=rows(["x"], [(11,), (12,), (13,), (14,)]),
    )
    b = tbl(named("x", range(1, 101)), row_sketch=rows(["x"], [(11,), (12,)]))
    out = feats(a, b)
    assert out["ab_row_containment"] == pytest.approx(1.0)
    assert out["ba_row_containment"] == pytest.approx(0.5)
    assert out["diff_row_containment"] == pytest.approx(0.5)


def test_row_containment_uses_coarse_hashes_for_rounded_pairs() -> None:
    # Hand-made alignment: x is paired as ROUNDED, so the coarse field must be used.
    a = tbl(named("x", range(1, 101)), row_sketch=rows(["x"], [(11,), (12,)]))
    b = tbl(named("x", range(1, 101)), row_sketch=rows(["x"], [(99,), (98,)]))
    ab, ba = aligned(a, b)
    rounded = dataclasses.replace(ab.pairs[0].transform, kind=tr.TransformKind.ROUNDED, step=10.0)
    ab = dataclasses.replace(ab, pairs=(dataclasses.replace(ab.pairs[0], transform=rounded),))
    b_rows = dataclasses.replace(
        b.rows,
        rows=tuple(dataclasses.replace(r, coarse=(12 + i,)) for i, r in enumerate(b.rows.rows)),
    )
    b = dataclasses.replace(b, rows=b_rows)
    out = pf.pair_features(a, b, ab, ba)
    # b's coarse hashes (12, 13) against a's coarse hashes (12, 13): every row matches.
    assert out["ab_row_containment"] == pytest.approx(1.0)


def test_row_containment_nan_when_a_side_has_no_comparable_row() -> None:
    # Contract v1.1: the shared threshold is 1, and every row of b scores above it,
    # so neither direction has comparable rows on both sides.
    a_rows = dataclasses.replace(rows(["x"], [(11,), (12,)]), threshold=1)
    b_rows = rows(["x"], [(11,), (12,)])
    b_rows = dataclasses.replace(
        b_rows, rows=tuple(dataclasses.replace(r, score=5 + i) for i, r in enumerate(b_rows.rows))
    )
    a = tbl(named("x", range(1, 101)), row_sketch=a_rows)
    b = tbl(named("x", range(1, 101)), row_sketch=b_rows)
    out = feats(a, b)
    assert isnan(out["ab_row_containment"])  # b as child: none of its rows score <= 1
    assert isnan(out["ba_row_containment"])  # b as parent: none of its rows score <= 1
    assert isnan(out["diff_row_containment"])


@pytest.mark.parametrize(
    "a_rows, b_rows",
    [
        (None, None),
        (rows(["x"], [(11,)]), None),
        (rows(["x"], []), rows(["x"], [(11,)])),
        (rows(["other"], [(11,)]), rows(["x"], [(11,)])),  # no mapped column
    ],
)
def test_row_containment_nan_when_not_computable(a_rows: Any, b_rows: Any) -> None:
    a = tbl(named("x", range(1, 101)), row_sketch=a_rows)
    b = tbl(named("x", range(1, 101)), row_sketch=b_rows)
    out = feats(a, b)
    assert isnan(out["ab_row_containment"])
    assert isnan(out["diff_row_containment"])


# --------------------------------------------------------------------------- edge cases


def test_table_without_columns_gives_nan_not_error() -> None:
    a = tbl(X, GONE)
    empty = tbl(n_rows=0)
    out = feats(a, empty)
    assert all(type(v) is float and not math.isinf(v) for v in out.values())
    assert isnan(out["ab_share_new"])  # the child has no columns
    assert isnan(out["ab_containment_wmean"])
    assert isnan(out["ab_containment_min"])
    assert out["ab_share_dropped"] == pytest.approx(1.0)
    assert out["ab_row_ratio"] == 0.0
    assert isnan(out["ba_row_ratio"])  # parent side has 0 rows
    assert out["ab_col_ratio"] == 0.0
    assert isnan(out["ba_col_ratio"])
    assert out["name_jaccard"] == 0.0
    both_empty = feats(tbl(n_rows=0), tbl(n_rows=0))
    assert isnan(both_empty["name_jaccard"])


def test_all_null_columns_have_zero_weight() -> None:
    # n_distinct == 0 gives weight 0, so the share among child columns is undefined.
    a = tbl(named("x", [], n_distinct=0))
    b = tbl(named("y", [], n_distinct=0))
    out = feats(a, b)
    assert isnan(out["ab_share_new"])
    assert isnan(out["ab_value_cover"])


def test_alignment_with_unknown_column_raises() -> None:
    a = tbl(X, GONE)
    b = tbl(X, EXTRA)
    ab, ba = aligned(a, b)
    with pytest.raises(ValueError):
        pf.pair_features(a, b, ba, ab)  # directions swapped: names don't fit
    bad = dataclasses.replace(ab, new=(*ab.new, "missing"))
    with pytest.raises(ValueError):
        pf.pair_features(a, b, bad, ba)


def test_same_inputs_same_output() -> None:
    a = tbl(X, GONE)
    b = tbl(X, EXTRA)
    ab, ba = aligned(a, b)
    first = pf.pair_features(a, b, ab, ba)
    second = pf.pair_features(a, b, ab, ba)
    for name in EXPECTED_NAMES:
        x, y = first[name], second[name]
        assert (isnan(x) and isnan(y)) or x == y, name


# --------------------------------------------------------------------------- golden


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    tables = build_golden().tables
    return {
        k: ts.sketch_table(
            canon.canonicalize(df), salt="golden-salt", settings=settings_mod.chosen_settings()
        )
        for k, df in tables.items()
    }


def test_golden_child_b_points_from_a(golden: dict[str, Any]) -> None:
    out = feats(golden["A"], golden["B"])  # ab: A is the parent of B
    assert out["ab_row_ratio"] == pytest.approx(0.6)
    assert out["ab_share_dropped"] > 0  # city
    assert out["ab_share_rounded"] > 0  # income
    assert out["ab_share_exact"] > 0  # age, bought
    assert out["diff_row_ratio"] < 0
    assert out["diff_share_new"] < 0  # as B's parent, A would add city


def test_golden_unrelated_e_has_little_value_cover(golden: dict[str, Any]) -> None:
    real = feats(golden["A"], golden["B"])
    unrelated = feats(golden["A"], golden["E"])
    assert unrelated["ab_containment_wmean"] < real["ab_containment_wmean"]
