"""Contract tests for datasetdna/align/transforms.py (OWNER).

See docs/contracts/transforms.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.owner import import_owner_module
from tests.transform_helpers import BASE_Q, BOOLEAN, CATEGORICAL, TEXT, cat, num, vs

pytestmark = pytest.mark.owner_pending
tr = import_owner_module("datasetdna.align.transforms")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")
mut = import_owner_module("benchmark.mutations")

SALT = "datasetdna-test-salt"

PARENT_HASHES = list(range(1000, 1100))  # 100 distinct parent values
OTHER_HASHES = list(range(5000, 5100))  # disjoint from the parent


def scaled_q(a: float, b: float) -> tuple[float, ...]:
    return tuple(a * q + b for q in BASE_Q)


def parent_num(**kwargs: Any) -> Any:
    kwargs.setdefault("decimals", 3)
    return num(PARENT_HASHES, **kwargs)


# --------------------------------------------------------------------------- types


def test_kind_values() -> None:
    assert {k.name: k.value for k in tr.TransformKind} == {
        "EXACT": "exact",
        "ROUNDED": "rounded",
        "SCALED": "scaled",
        "BINNED": "binned",
        "RECODED": "recoded",
        "UNKNOWN": "unknown",
    }


def test_constants() -> None:
    assert tr.SCORE_FLOOR == 0.5
    assert tr.ROUND_TOL == 0.1
    assert tr.ROUND_FIT_TOL == 0.1
    assert tr.IDENTITY_TOL == 0.01
    assert tr.MAX_BINS == 50
    kinds = tr.TransformKind
    expected = (kinds.EXACT, kinds.ROUNDED, kinds.BINNED, kinds.RECODED, kinds.SCALED)
    assert tuple(tr.DETECTORS) == expected


def test_result_is_frozen() -> None:
    res = tr.detect_transform(parent_num(), parent_num())
    with pytest.raises(AttributeError):
        res.kind = tr.TransformKind.UNKNOWN


# --------------------------------------------------------------------------- containment


def test_containment_same_k_matches_owner_estimator() -> None:
    a = vs([1, 2, 3, 4], k=16)
    b = vs([2, 3, 4, 9], k=16)
    assert tr.containment(a, b) == cs.estimate_containment(a, b) == 0.75


def test_containment_cuts_parent_to_smaller_k() -> None:
    child = vs([1, 2, 3, 4], k=4, n_distinct=10)
    parent = vs([1, 2, 3, 5, 6, 7, 8, 9], k=8, n_distinct=20)
    # The parent is cut to (1, 2, 3, 5) at k=4; both thresholds then cap at 4 and 5.
    assert tr.containment(child, parent) == pytest.approx(0.75)


def test_containment_cuts_child_to_smaller_k() -> None:
    child = vs([1, 2, 3, 5, 6, 7, 8, 9], k=8, n_distinct=20)
    parent = vs([1, 2, 3, 4], k=4, n_distinct=10)
    # The child is cut to (1, 2, 3, 5); below the shared threshold 4: {1, 2, 3} vs {1, 2, 3, 4}.
    assert tr.containment(child, parent) == pytest.approx(1.0)


def test_containment_does_not_modify_inputs() -> None:
    child = vs([1, 2, 3, 4], k=4, n_distinct=10)
    parent = vs([1, 2, 3, 5, 6, 7, 8, 9], k=8, n_distinct=20)
    before = (child, parent)
    tr.containment(child, parent)
    assert (child, parent) == before
    assert parent.k == 8 and len(parent.values) == 8


def test_containment_method_mismatch_raises() -> None:
    a = vs([1, 2, 3], k=16)
    b = cs.ValueSketch(method=cs.SketchMethod.MINHASH, k=16, n_distinct=3, values=(1,) * 16)
    with pytest.raises(ValueError):
        tr.containment(a, b)


def test_containment_minhash_cut() -> None:
    sig = tuple(range(100, 132))
    a = cs.ValueSketch(method=cs.SketchMethod.MINHASH, k=32, n_distinct=50, values=sig)
    b = cs.ValueSketch(method=cs.SketchMethod.MINHASH, k=16, n_distinct=50, values=sig[:16])
    expected = cs.estimate_containment(
        cs.ValueSketch(method=cs.SketchMethod.MINHASH, k=16, n_distinct=50, values=sig[:16]), b
    )
    assert tr.containment(a, b) == pytest.approx(expected)
    assert tr.containment(a, b) == pytest.approx(1.0)


# --------------------------------------------------------------------------- quantile_fit


def test_quantile_fit_exact_line() -> None:
    fit = tr.quantile_fit(scaled_q(2.0, 3.0), BASE_Q)
    assert fit is not None
    a, b, r2 = fit
    assert a == pytest.approx(2.0)
    assert b == pytest.approx(3.0)
    assert r2 == pytest.approx(1.0)


def test_quantile_fit_negative_slope() -> None:
    fit = tr.quantile_fit(scaled_q(-0.5, 1.0), BASE_Q)
    assert fit is not None
    assert fit[0] == pytest.approx(-0.5)
    assert fit[2] == pytest.approx(1.0)


def test_quantile_fit_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    p = np.sort(rng.normal(size=19))
    c = 3 * p + rng.normal(scale=0.5, size=19)
    fit = tr.quantile_fit(tuple(c), tuple(p))
    assert fit is not None
    a, b, r2 = fit
    slope, intercept = np.polyfit(p, c, 1)
    assert a == pytest.approx(slope)
    assert b == pytest.approx(intercept)
    assert r2 == pytest.approx(np.corrcoef(p, c)[0, 1] ** 2)
    assert 0.0 <= r2 <= 1.0


@pytest.mark.parametrize(
    ("child_q", "parent_q"),
    [
        (None, BASE_Q),
        (BASE_Q, None),
        ((), ()),
        (BASE_Q[:5], BASE_Q),
        ((5.0,) * 19, BASE_Q),  # flat child
        (BASE_Q, (5.0,) * 19),  # flat parent
    ],
)
def test_quantile_fit_none_cases(child_q: Any, parent_q: Any) -> None:
    assert tr.quantile_fit(child_q, parent_q) is None


# --------------------------------------------------------------------------- score_exact


def test_exact_full_copy() -> None:
    assert tr.score_exact(parent_num(), parent_num()) == 1.0


def test_exact_disjoint() -> None:
    assert tr.score_exact(num(OTHER_HASHES), parent_num()) == 0.0


def test_exact_partial() -> None:
    child = num(PARENT_HASHES[:50] + OTHER_HASHES[:50])
    assert tr.score_exact(child, parent_num()) == pytest.approx(0.5)


def test_exact_empty_sides_score_zero() -> None:
    empty = num([], quantiles=None)
    assert tr.score_exact(empty, parent_num()) == 0.0
    assert tr.score_exact(parent_num(), empty) == 0.0


def test_exact_ignores_kind() -> None:
    assert tr.score_exact(cat(PARENT_HASHES), parent_num()) == 1.0


# --------------------------------------------------------------------------- score_rounded


def levels_for(child_hashes: list[int]) -> list[tuple[float, Any]]:
    """Parent levels: steps 2, 5 and 10 hold every child value, step 20 only half."""
    half = child_hashes[: len(child_hashes) // 2] + OTHER_HASHES[:10]
    return [
        (2.0, vs(child_hashes + OTHER_HASHES[:30])),
        (5.0, vs(child_hashes + OTHER_HASHES[:20])),
        (10.0, vs(child_hashes)),
        (20.0, vs(half)),
    ]


ROUND_CHILD = list(range(7000, 7020))  # 20 distinct rounded values


def test_rounded_level_path_picks_largest_good_step() -> None:
    child = num(ROUND_CHILD, decimals=0)
    parent = parent_num(rounded=levels_for(ROUND_CHILD))
    score, step = tr.score_rounded(child, parent)
    assert step == 10.0
    assert score == pytest.approx(1.0)


def test_rounded_level_order_does_not_matter() -> None:
    child = num(ROUND_CHILD, decimals=0)
    levels = levels_for(ROUND_CHILD)
    a = tr.score_rounded(child, parent_num(rounded=levels))
    b = tr.score_rounded(child, parent_num(rounded=list(reversed(levels))))
    assert a == b


def test_rounded_tolerance_admits_slightly_lower_level() -> None:
    child = num(ROUND_CHILD, decimals=0)
    # Step 5 holds all 20 values, step 10 holds 19 of 20 (0.95, within ROUND_TOL).
    levels = [(5.0, vs(ROUND_CHILD)), (10.0, vs([*ROUND_CHILD[:19], 9999]))]
    score, step = tr.score_rounded(child, parent_num(rounded=levels))
    assert step == 10.0
    assert score == pytest.approx(1.0)


def test_rounded_tolerance_rejects_much_lower_level() -> None:
    child = num(ROUND_CHILD, decimals=0)
    # Step 10 holds only 16 of 20 (0.8): more than ROUND_TOL below the best.
    levels = [(5.0, vs(ROUND_CHILD)), (10.0, vs([*ROUND_CHILD[:16], 9999]))]
    _, step = tr.score_rounded(child, parent_num(rounded=levels))
    assert step == 5.0


def test_rounded_subtracts_exact_containment() -> None:
    child_hashes = PARENT_HASHES[:5] + ROUND_CHILD[:15]  # 5 of 20 already exact
    child = num(child_hashes, decimals=0)
    parent = parent_num(rounded=[(10.0, vs(child_hashes))])
    score, step = tr.score_rounded(child, parent)
    assert step == 10.0
    assert score == pytest.approx(1.0 - 0.25)


def test_rounded_multiplies_null_agreement() -> None:
    child = num(ROUND_CHILD, decimals=0, null_rate=0.2)
    parent = parent_num(rounded=[(10.0, vs(ROUND_CHILD))])
    score, _ = tr.score_rounded(child, parent)
    assert score == pytest.approx(0.8)


def test_rounded_exact_copy_is_not_rounding() -> None:
    # Every level holds the child, but so do the exact values: nothing to explain.
    parent = parent_num(rounded=[(10.0, vs(PARENT_HASHES))])
    assert tr.score_rounded(parent_num(), parent) == (0.0, None)


def test_rounded_non_numeric_scores_zero() -> None:
    parent = parent_num(rounded=[(10.0, vs(ROUND_CHILD))])
    assert tr.score_rounded(cat(ROUND_CHILD), parent) == (0.0, None)
    child = num(ROUND_CHILD, decimals=0)
    assert tr.score_rounded(child, cat(PARENT_HASHES)) == (0.0, None)


def test_rounded_fallback_without_levels() -> None:
    child_q = tuple(float(round(q * 1.03 + 0.4)) for q in BASE_Q)
    child = num(ROUND_CHILD, decimals=0, quantiles=child_q)
    parent = parent_num(decimals=3)
    fit = tr.quantile_fit(child_q, BASE_Q)
    assert fit is not None
    score, step = tr.score_rounded(child, parent)
    assert step is None
    assert score == pytest.approx(fit[2])


def test_rounded_fallback_when_levels_explain_nothing() -> None:
    child = num(ROUND_CHILD, decimals=0, quantiles=BASE_Q)
    parent = parent_num(decimals=3, rounded=[(10.0, vs(OTHER_HASHES))])
    score, step = tr.score_rounded(child, parent)
    assert step is None
    assert score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("child_decimals", "parent_decimals", "child_q"),
    [
        (3, 3, BASE_Q),  # no fewer decimals
        (4, 3, BASE_Q),  # more decimals
        (None, 3, BASE_Q),
        (0, None, BASE_Q),
        (0, 3, scaled_q(1.5, 0.0)),  # slope too far from 1
        (0, 3, scaled_q(1.0, 20.0)),  # offset too far from 0 (spread is 90)
        (0, 3, None),  # no quantiles
    ],
)
def test_rounded_fallback_gates(child_decimals: Any, parent_decimals: Any, child_q: Any) -> None:
    child = num(ROUND_CHILD, decimals=child_decimals, quantiles=child_q)
    parent = parent_num(decimals=parent_decimals)
    assert tr.score_rounded(child, parent) == (0.0, None)


def test_rounded_fallback_edge_of_tolerance() -> None:
    # Slope 1.09 and offset 8.9 (spread 90, so 9.0 allowed) are both inside ROUND_FIT_TOL.
    child = num(ROUND_CHILD, decimals=0, quantiles=scaled_q(1.09, 8.9))
    score, step = tr.score_rounded(child, parent_num(decimals=3))
    assert step is None
    assert score == pytest.approx(1.0)


def test_rounded_fallback_scales_with_exact_and_nulls() -> None:
    child = num(PARENT_HASHES[:5] + ROUND_CHILD[:15], decimals=0, null_rate=0.1)
    score, _ = tr.score_rounded(child, parent_num(decimals=3))
    assert score == pytest.approx(1.0 * 0.75 * 0.9)


# --------------------------------------------------------------------------- score_scaled


def test_scaled_unit_change() -> None:
    child = num(OTHER_HASHES, decimals=3, quantiles=scaled_q(2.54, 3.0))
    score, a, b = tr.score_scaled(child, parent_num())
    assert score == pytest.approx(1.0)
    assert a == pytest.approx(2.54)
    assert b == pytest.approx(3.0)


def test_scaled_standardize_like() -> None:
    child = num(OTHER_HASHES, decimals=6, quantiles=scaled_q(1 / 25, -55 / 25))
    score, a, b = tr.score_scaled(child, parent_num())
    assert score == pytest.approx(1.0)
    assert a == pytest.approx(0.04)
    assert b == pytest.approx(-2.2)


@pytest.mark.parametrize(
    "child_q",
    [
        BASE_Q,
        scaled_q(1.005, 0.0),
        scaled_q(1.0, 0.8),  # 0.8 <= 0.01 * 90
        scaled_q(0.995, -0.5),
    ],
)
def test_scaled_near_identity_is_not_scaling(child_q: tuple[float, ...]) -> None:
    child = num(OTHER_HASHES, decimals=3, quantiles=child_q)
    assert tr.score_scaled(child, parent_num()) == (0.0, None, None)


def test_scaled_just_outside_identity() -> None:
    child = num(OTHER_HASHES, decimals=3, quantiles=scaled_q(1.0, 1.0))  # 1.0 > 0.9
    score, a, b = tr.score_scaled(child, parent_num())
    assert score == pytest.approx(1.0)
    assert a == pytest.approx(1.0)
    assert b == pytest.approx(1.0)


def test_scaled_more_distinct_than_parent_is_zero() -> None:
    child = num(list(range(5000, 5200)), quantiles=scaled_q(2.0, 0.0))
    assert tr.score_scaled(child, parent_num()) == (0.0, None, None)


def test_scaled_missing_pieces_score_zero() -> None:
    child = num(OTHER_HASHES, quantiles=None)
    assert tr.score_scaled(child, parent_num()) == (0.0, None, None)
    assert tr.score_scaled(num(OTHER_HASHES, quantiles=scaled_q(2, 0)), cat(PARENT_HASHES)) == (
        0.0,
        None,
        None,
    )
    flat = num(OTHER_HASHES, quantiles=(7.0,) * 19)
    assert tr.score_scaled(flat, parent_num()) == (0.0, None, None)


def test_scaled_weighted_by_exact_and_nulls() -> None:
    child = num(PARENT_HASHES[:50] + OTHER_HASHES[:50], quantiles=scaled_q(3, 0), null_rate=0.3)
    score, _, _ = tr.score_scaled(child, parent_num(null_rate=0.1))
    assert score == pytest.approx(1.0 * 0.5 * 0.8)


# --------------------------------------------------------------------------- score_binned

CODES_Q = tuple(float(min(4, i // 4)) for i in range(19))  # 0,0,0,0,1,...,4


def codes(n: int = 5, **kwargs: Any) -> Any:
    kwargs.setdefault("decimals", 0)
    kwargs.setdefault("quantiles", CODES_Q)
    return num(list(range(1, n + 1)), **kwargs)


def test_binned_typical() -> None:
    score, n_bins = tr.score_binned(codes(), parent_num())
    assert score == pytest.approx(1.0)
    assert n_bins == 5


def test_binned_weighted_by_exact_and_nulls() -> None:
    parent = num([*PARENT_HASHES, 1, 2], decimals=3, null_rate=0.05)
    score, n_bins = tr.score_binned(codes(), parent)
    assert score == pytest.approx((1 - 2 / 5) * 0.95)
    assert n_bins == 5


@pytest.mark.parametrize(
    ("child", "parent"),
    [
        (codes(decimals=1), parent_num()),
        (codes(decimals=None), parent_num()),
        (codes(1, quantiles=(0.0,) * 19), parent_num()),
        (
            num(list(range(1, 52)), decimals=0, quantiles=tuple(float(i) for i in range(19))),
            num(list(range(1000, 1200)), decimals=3),
        ),
        (codes(), num(list(range(100, 109)), decimals=0)),  # parent has fewer than 2 x 5
        (codes(quantiles=(*CODES_Q[:-1], 5.0)), parent_num()),  # code above n-1
        (codes(quantiles=(-1.0, *CODES_Q[1:])), parent_num()),  # negative code
        (codes(quantiles=None), parent_num()),
        (codes(quantiles=()), parent_num()),
        (codes(), cat(PARENT_HASHES)),
        (cat(list(range(1, 6))), parent_num()),
    ],
)
def test_binned_gates(child: Any, parent: Any) -> None:
    assert tr.score_binned(child, parent) == (0.0, None)


def test_binned_edges_allowed() -> None:
    # Exactly 2 x n parent values, and 50 codes.
    assert tr.score_binned(codes(), num(list(range(100, 110)), decimals=0))[1] == 5
    fifty = num(list(range(1, 51)), decimals=0, quantiles=tuple(float(i) for i in range(19)))
    assert tr.score_binned(fifty, parent_num())[1] == 50


# --------------------------------------------------------------------------- score_recoded

PARENT_CATS = [11, 12, 13, 14]
FRESH_CATS = [21, 22, 23, 24]


@pytest.mark.parametrize("parent_kind", [CATEGORICAL, TEXT, BOOLEAN])
def test_recoded_fresh_labels(parent_kind: Any) -> None:
    assert tr.score_recoded(cat(FRESH_CATS), cat(PARENT_CATS, kind=parent_kind)) == 1.0


def test_recoded_integer_encoding_child_is_numeric() -> None:
    child = num([1, 2, 3, 4], decimals=0, quantiles=CODES_Q)
    assert tr.score_recoded(child, cat(PARENT_CATS)) == 1.0


def test_recoded_sample_lost_a_category() -> None:
    assert tr.score_recoded(cat(FRESH_CATS[:3]), cat(PARENT_CATS)) == pytest.approx(0.75)


def test_recoded_weighted_by_exact_and_nulls() -> None:
    child = cat([11, 22, 23, 24], null_rate=0.4)
    score = tr.score_recoded(child, cat(PARENT_CATS, null_rate=0.2))
    assert score == pytest.approx(0.75 * 1.0 * 0.8)


@pytest.mark.parametrize(
    ("child", "parent"),
    [
        (cat([*FRESH_CATS, 25]), cat(PARENT_CATS)),  # gained a category
        (cat(FRESH_CATS), num(PARENT_CATS)),  # numeric parent
        (cat([21]), cat([11])),  # parent has one category
        (cat([]), cat(PARENT_CATS)),  # empty child
        (cat(PARENT_CATS), cat(PARENT_CATS)),  # exact copy: nothing recoded
    ],
)
def test_recoded_zero_cases(child: Any, parent: Any) -> None:
    assert tr.score_recoded(child, parent) == 0.0


# --------------------------------------------------------------------------- detect_transform


def assert_params(res: Any, **expected: Any) -> None:
    for field in ("step", "factor", "offset", "n_bins"):
        value = getattr(res, field)
        if field in expected:
            assert value == pytest.approx(expected[field])
        else:
            assert value is None, field


def test_detect_self_is_exact() -> None:
    res = tr.detect_transform(parent_num(), parent_num())
    assert res.kind == tr.TransformKind.EXACT
    assert res.score == 1.0
    assert_params(res)
    assert set(res.scores) == set(tr.DETECTORS)
    assert res.scores[tr.TransformKind.EXACT] == 1.0


def test_detect_scaled() -> None:
    child = num(OTHER_HASHES, decimals=3, quantiles=scaled_q(2.54, 3.0))
    res = tr.detect_transform(child, parent_num())
    assert res.kind == tr.TransformKind.SCALED
    assert res.score == pytest.approx(1.0)
    assert_params(res, factor=2.54, offset=3.0)


def test_detect_rounded_with_step() -> None:
    child = num(ROUND_CHILD, decimals=0)
    res = tr.detect_transform(child, parent_num(rounded=levels_for(ROUND_CHILD)))
    assert res.kind == tr.TransformKind.ROUNDED
    assert_params(res, step=10.0)


def test_detect_exact_beats_weaker_rounding_and_drops_its_step() -> None:
    # 12 of 20 child values are exact (0.6); a level holds all 20 (rounded 1.0 - 0.6 = 0.4).
    child_hashes = PARENT_HASHES[:12] + ROUND_CHILD[:8]
    child = num(child_hashes, decimals=3)
    res = tr.detect_transform(child, parent_num(rounded=[(10.0, vs(child_hashes))]))
    assert res.scores[tr.TransformKind.ROUNDED] == pytest.approx(0.4)
    assert res.kind == tr.TransformKind.EXACT
    assert res.score == pytest.approx(0.6)
    assert_params(res)


def test_detect_rounded_fallback_beats_equal_scaled() -> None:
    # Slope 1.05 is outside IDENTITY_TOL (so SCALED scores) but inside ROUND_FIT_TOL
    # (so the rounding fallback scores the same): the tie goes to ROUNDED.
    child = num(OTHER_HASHES[:20], decimals=0, quantiles=scaled_q(1.05, 0.0))
    res = tr.detect_transform(child, parent_num(decimals=3))
    kinds = tr.TransformKind
    assert res.scores[kinds.ROUNDED] == pytest.approx(res.scores[kinds.SCALED])
    assert res.scores[kinds.ROUNDED] > 0.9
    assert res.kind == kinds.ROUNDED
    assert_params(res)  # fallback: step is None


def test_detect_binned() -> None:
    res = tr.detect_transform(codes(), parent_num())
    assert res.kind == tr.TransformKind.BINNED
    assert_params(res, n_bins=5)


def test_detect_recoded() -> None:
    res = tr.detect_transform(cat(FRESH_CATS), cat(PARENT_CATS))
    assert res.kind == tr.TransformKind.RECODED
    assert res.score == 1.0
    assert_params(res)


def test_detect_unknown_keeps_best_score() -> None:
    # Unrelated categorical column with twice the categories: every detector is weak.
    child = cat(OTHER_HASHES[:10])
    parent = cat([*PARENT_HASHES[:5], OTHER_HASHES[0]])
    res = tr.detect_transform(child, parent)
    assert res.kind == tr.TransformKind.UNKNOWN
    assert res.score == pytest.approx(max(res.scores.values()))
    assert res.score < tr.SCORE_FLOOR
    assert_params(res)
    assert set(res.scores) == set(tr.DETECTORS)


def test_detect_floor_is_inclusive() -> None:
    child = num(PARENT_HASHES[:50] + OTHER_HASHES[:50], quantiles=None)
    res = tr.detect_transform(child, parent_num(), floor=0.5)
    assert res.scores[tr.TransformKind.EXACT] == pytest.approx(0.5)
    assert res.kind == tr.TransformKind.EXACT
    higher = tr.detect_transform(child, parent_num(), floor=0.51)
    assert higher.kind == tr.TransformKind.UNKNOWN
    assert higher.score == pytest.approx(0.5)


def test_detect_floor_one_allowed() -> None:
    assert tr.detect_transform(parent_num(), parent_num(), floor=1.0).kind == "exact"


@pytest.mark.parametrize("floor", [0.0, -0.1, 1.01, 2.0])
def test_detect_bad_floor_raises(floor: float) -> None:
    with pytest.raises(ValueError):
        tr.detect_transform(parent_num(), parent_num(), floor=floor)


def test_detect_method_mismatch_raises() -> None:
    minhash = cs.ValueSketch(
        method=cs.SketchMethod.MINHASH, k=16, n_distinct=3, values=tuple(range(16))
    )
    with pytest.raises(ValueError):
        tr.detect_transform(num(exact=minhash), parent_num())


def test_detect_reads_no_names() -> None:
    child = num(OTHER_HASHES, decimals=3, quantiles=scaled_q(2.0, 0.0), name="price_usd")
    a = tr.detect_transform(child, parent_num(name="price_usd"))
    b = tr.detect_transform(child, parent_num(name="zzz"))
    assert a == b


# --------------------------------------------------------------------------- end to end
# Real mutations, canonicalized and sketched by the owner's earlier modules.


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 3000
    return pd.DataFrame(
        {
            "x": rng.normal(50, 10, n).round(3),
            "c": rng.choice(["alpha", "beta", "gamma", "delta"], n),
        }
    )


def _sketch(df: pd.DataFrame, budget_bytes: int | None = None) -> dict[str, Any]:
    from dataclasses import replace

    settings = ts.D3 if budget_bytes is None else replace(ts.D3, budget_bytes=budget_bytes)
    sk = ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=settings)
    return {c.name: c for c in sk.columns}


@pytest.fixture(scope="module")
def parent_df() -> pd.DataFrame:
    return _frame()


@pytest.fixture(scope="module")
def parent_sk(parent_df: pd.DataFrame) -> dict[str, Any]:
    return _sketch(parent_df)


def _child(parent_df: pd.DataFrame, fn: str, **params: Any) -> dict[str, Any]:
    res = getattr(mut, fn)(parent_df, np.random.default_rng(1), **params)
    return _sketch(res.child)


def test_e2e_identity_copy(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _sketch(parent_df.copy())
    for name in ("x", "c"):
        assert tr.detect_transform(child[name], parent_sk[name]).kind == "exact"


def test_e2e_sample_rows_is_exact(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "sample_rows", frac=0.5)
    assert tr.detect_transform(child["x"], parent_sk["x"]).kind == "exact"


def test_e2e_round(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "round_numeric", column="x", step=10.0)
    res = tr.detect_transform(child["x"], parent_sk["x"])
    assert res.kind == "rounded"
    assert res.step == 10.0


def test_e2e_scale(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "scale_numeric", column="x", factor=2.54, offset=3.0)
    res = tr.detect_transform(child["x"], parent_sk["x"])
    assert res.kind == "scaled"
    assert res.factor == pytest.approx(2.54, rel=0.01)
    assert res.offset == pytest.approx(3.0, abs=0.5)


def test_e2e_standardize(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "standardize", column="x")
    res = tr.detect_transform(child["x"], parent_sk["x"])
    assert res.kind == "scaled"
    assert res.factor == pytest.approx(0.1, rel=0.05)


def test_e2e_bin(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "bin_numeric", column="x", n_bins=5, strategy="quantile")
    res = tr.detect_transform(child["x"], parent_sk["x"])
    assert res.kind == "binned"
    assert res.n_bins == 5


def test_e2e_recode(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "recode_categories", column="c")
    assert tr.detect_transform(child["c"], parent_sk["c"]).kind == "recoded"


def test_e2e_integer_encode(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "integer_encode", column="c", order="random")
    assert tr.detect_transform(child["c"], parent_sk["c"]).kind == "recoded"


def test_e2e_noise_is_unknown(parent_df: pd.DataFrame, parent_sk: dict[str, Any]) -> None:
    child = _child(parent_df, "add_gaussian_noise", column="x", rel_scale=0.05)
    assert tr.detect_transform(child["x"], parent_sk["x"]).kind == "unknown"


def test_e2e_round_at_small_budget_uses_fallback(parent_df: pd.DataFrame) -> None:
    # At 32 KiB the parent keeps few or no rounded levels; the fallback still says ROUNDED.
    budget = 32 * 1024
    parent = _sketch(parent_df, budget)
    res_df = mut.round_numeric(parent_df, np.random.default_rng(1), column="x", step=10.0)
    child = _sketch(res_df.child, budget)
    res = tr.detect_transform(child["x"], parent["x"])
    assert res.kind == "rounded"
    assert res.step in (None, 10.0)
