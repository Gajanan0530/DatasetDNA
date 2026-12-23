"""Unit tests for datasetdna/models/calibrate.py (OWNER).

See docs/contracts/calibrate.md.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
from scipy.special import expit, logit

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
cal = import_owner_module("datasetdna.models.calibrate")


def _simulate(a: float, b: float, n: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Raw chances p whose true probability of yes is expit(a * logit(p) + b)."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.99, n)
    y = (rng.random(n) < expit(a * logit(p) + b)).astype(int)
    return p, y


# --------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert cal.EPS == 1e-6
    assert cal.N_BINS == 10


# --------------------------------------------------------------------------- Platt


def test_recovers_known_parameters() -> None:
    p, y = _simulate(2.0, -0.5)
    c = cal.PlattCalibrator().fit(p, y)
    assert isinstance(c.a_, float) and isinstance(c.b_, float)
    assert abs(c.a_ - 2.0) < 0.15
    assert abs(c.b_ + 0.5) < 0.15


def test_light_penalty_on_separable_data() -> None:
    # Perfectly separated answers: the fit should be steep but finite (alpha = 1e-4).
    p = np.linspace(0.05, 0.95, 40)
    p = p[np.abs(p - 0.5) > 0.02]
    y = (p > 0.5).astype(int)
    c = cal.PlattCalibrator().fit(p, y)
    assert math.isfinite(c.a_)
    assert 15.0 < c.a_ < 100.0


def test_transform_formula() -> None:
    p, y = _simulate(1.5, 0.3, n=5000, seed=1)
    c = cal.PlattCalibrator().fit(p, y)
    q = np.array([0.0, 1e-9, 0.2, 0.5, 0.9, 1.0])
    expected = expit(c.a_ * logit(np.clip(q, cal.EPS, 1 - cal.EPS)) + c.b_)
    out = c.transform(q)
    assert out.dtype == np.float64 and out.shape == q.shape
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)
    assert np.all((out > 0) & (out < 1))


def test_lowers_ece_on_held_out_data() -> None:
    p, y = _simulate(0.4, 0.8, n=20000, seed=2)  # overconfident and biased raw chances
    c = cal.PlattCalibrator().fit(p[:10000], y[:10000])
    before = cal.expected_calibration_error(p[10000:], y[10000:])
    after = cal.expected_calibration_error(c.transform(p[10000:]), y[10000:])
    assert after < before
    assert after < 0.03


def test_monotone_when_slope_positive() -> None:
    p, y = _simulate(2.0, 0.0, n=4000, seed=3)
    c = cal.PlattCalibrator().fit(p, y)
    assert c.a_ > 0
    grid = np.linspace(0, 1, 201)
    assert np.all(np.diff(c.transform(grid)) >= 0)


def test_symmetric_has_no_intercept_and_mirrors() -> None:
    p, y = _simulate(1.7, 0.0, n=6000, seed=4)
    c = cal.PlattCalibrator(symmetric=True).fit(p, y)
    assert c.b_ == 0.0
    assert c.transform(np.array([0.5]))[0] == 0.5
    grid = np.linspace(0, 1, 101)
    np.testing.assert_allclose(c.transform(1.0 - grid), 1.0 - c.transform(grid), atol=1e-12, rtol=0)


def test_symmetric_ignores_intercept_in_the_data() -> None:
    # The data have a strong intercept; the symmetric fit must not pick it up.
    p, y = _simulate(1.0, 1.5, n=6000, seed=5)
    sym = cal.PlattCalibrator(symmetric=True).fit(p, y)
    assert sym.b_ == 0.0
    assert sym.transform(np.array([0.5]))[0] == 0.5
    plain = cal.PlattCalibrator().fit(p, y)
    assert plain.b_ > 1.0


def test_symmetric_fit_is_order_free() -> None:
    p, y = _simulate(1.3, 0.0, n=4000, seed=6)
    c1 = cal.PlattCalibrator(symmetric=True).fit(p, y)
    c2 = cal.PlattCalibrator(symmetric=True).fit(1.0 - p, 1 - y)
    assert abs(c1.a_ - c2.a_) < 1e-6


def test_symmetric_accepts_a_single_class() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(0.3, 0.95, 500)
    c = cal.PlattCalibrator(symmetric=True).fit(p, np.ones(500, dtype=int))
    assert math.isfinite(c.a_)
    assert c.transform(np.array([0.5]))[0] == 0.5


def test_bool_targets_accepted() -> None:
    p, y = _simulate(1.0, 0.0, n=2000, seed=8)
    a = cal.PlattCalibrator().fit(p, y).a_
    b = cal.PlattCalibrator().fit(p, y.astype(bool)).a_
    assert abs(a - b) < 1e-9


def test_inputs_not_modified() -> None:
    p, y = _simulate(1.0, 0.0, n=2000, seed=9)
    p0, y0 = p.copy(), y.copy()
    c = cal.PlattCalibrator().fit(p, y)
    c.transform(p)
    cal.expected_calibration_error(p, y)
    cal.brier_score(p, y)
    cal.reliability_bins(p, y)
    np.testing.assert_array_equal(p, p0)
    np.testing.assert_array_equal(y, y0)


def test_repeatable_and_picklable() -> None:
    p, y = _simulate(1.2, -0.2, n=3000, seed=10)
    c1 = cal.PlattCalibrator().fit(p, y)
    c2 = cal.PlattCalibrator().fit(p, y)
    np.testing.assert_array_equal(c1.transform(p), c2.transform(p))
    clone = pickle.loads(pickle.dumps(c1))
    np.testing.assert_array_equal(c1.transform(p), clone.transform(p))


def test_transform_empty() -> None:
    p, y = _simulate(1.0, 0.0, n=500, seed=11)
    c = cal.PlattCalibrator().fit(p, y)
    assert c.transform(np.zeros(0)).shape == (0,)


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        cal.PlattCalibrator().transform(np.array([0.5]))


_P = np.array([0.1, 0.4, 0.6, 0.9])
_Y = np.array([0, 0, 1, 1])


@pytest.mark.parametrize(
    ("p", "y", "symmetric"),
    [
        (np.zeros(0), np.zeros(0, dtype=int), False),
        (_P, _Y[:3], False),
        (np.array([0.1, 1.2, 0.5, 0.4]), _Y, False),
        (np.array([0.1, np.nan, 0.5, 0.4]), _Y, False),
        (_P, np.array([0, 2, 1, 1]), False),
        (_P.reshape(2, 2), _Y.reshape(2, 2), False),
        (_P, np.ones(4, dtype=int), False),
        (np.full(4, 0.3), _Y, False),
        (np.zeros(0), np.zeros(0, dtype=int), True),
        (np.array([0.1, -0.2, 0.5, 0.4]), _Y, True),
    ],
    ids=[
        "empty",
        "length",
        "above-one",
        "nan",
        "bad-y",
        "2-D",
        "one-class",
        "one-value",
        "sym-empty",
        "sym-negative",
    ],
)
def test_fit_rejects_bad_input(p: np.ndarray, y: np.ndarray, symmetric: bool) -> None:
    with pytest.raises(ValueError):
        cal.PlattCalibrator(symmetric=symmetric).fit(p, y)


def test_transform_rejects_bad_p() -> None:
    p, y = _simulate(1.0, 0.0, n=500, seed=12)
    c = cal.PlattCalibrator().fit(p, y)
    for bad in (np.array([1.5]), np.array([np.nan]), np.array([[0.5]])):
        with pytest.raises(ValueError):
            c.transform(bad)


# --------------------------------------------------------------------------- metrics


def test_ece_by_hand() -> None:
    # Bin 0: p 0.05, 0.05 -> mean 0.05, frac 0.5 -> gap 0.45, weight 2/5.
    # Bin 9: p 0.95, 0.95, 1.0 -> mean 0.9667, frac 1.0 -> gap 0.0333, weight 3/5.
    p = np.array([0.05, 0.05, 0.95, 0.95, 1.0])
    y = np.array([0, 1, 1, 1, 1])
    expected = 2 / 5 * 0.45 + 3 / 5 * abs(1.0 - (0.95 + 0.95 + 1.0) / 3)
    assert cal.expected_calibration_error(p, y) == pytest.approx(expected, abs=1e-12)


def test_ece_perfect_is_zero() -> None:
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert cal.expected_calibration_error(p, y) == pytest.approx(0.0, abs=1e-12)


def test_ece_bin_count_matters() -> None:
    p = np.array([0.12, 0.18])
    y = np.array([0, 1])
    # 10 bins: one bin, mean 0.15, frac 0.5 -> 0.35.
    assert cal.expected_calibration_error(p, y) == pytest.approx(0.35, abs=1e-12)
    # 20 bins: two bins -> (0.12 + 0.82) / 2 = 0.47.
    assert cal.expected_calibration_error(p, y, n_bins=20) == pytest.approx(0.47, abs=1e-12)


def test_brier_by_hand() -> None:
    p = np.array([0.0, 1.0, 0.5, 0.8])
    y = np.array([0, 1, 1, 0])
    assert cal.brier_score(p, y) == pytest.approx((0 + 0 + 0.25 + 0.64) / 4, abs=1e-12)


def test_reliability_bins() -> None:
    p = np.array([0.05, 0.05, 0.95, 0.95, 1.0, 0.31])
    y = np.array([0, 1, 1, 1, 1, 0])
    bins = cal.reliability_bins(p, y)
    assert len(bins) == 10
    assert [b.count for b in bins] == [2, 0, 0, 1, 0, 0, 0, 0, 0, 3]
    assert bins[0].lo == 0.0 and bins[0].hi == pytest.approx(0.1)
    assert bins[9].lo == pytest.approx(0.9) and bins[9].hi == 1.0
    assert bins[0].mean_p == pytest.approx(0.05) and bins[0].frac_pos == pytest.approx(0.5)
    assert bins[3].mean_p == pytest.approx(0.31) and bins[3].frac_pos == 0.0
    assert math.isnan(bins[1].mean_p) and math.isnan(bins[1].frac_pos)
    with pytest.raises(AttributeError):
        bins[0].count = 5
    ece = sum(b.count / len(p) * abs(b.frac_pos - b.mean_p) for b in bins if b.count)
    assert cal.expected_calibration_error(p, y) == pytest.approx(ece, abs=1e-12)
    assert len(cal.reliability_bins(p, y, n_bins=4)) == 4


@pytest.mark.parametrize("fn", ["expected_calibration_error", "brier_score", "reliability_bins"])
@pytest.mark.parametrize(
    ("p", "y"),
    [
        (np.zeros(0), np.zeros(0, dtype=int)),
        (np.array([0.5, 0.4]), np.array([1])),
        (np.array([1.1]), np.array([1])),
        (np.array([np.nan]), np.array([1])),
        (np.array([0.5]), np.array([3])),
    ],
    ids=["empty", "length", "above-one", "nan", "bad-y"],
)
def test_metrics_reject_bad_input(fn: str, p: np.ndarray, y: np.ndarray) -> None:
    with pytest.raises(ValueError):
        getattr(cal, fn)(p, y)


@pytest.mark.parametrize("n_bins", [0, -3])
def test_bad_bin_count(n_bins: int) -> None:
    with pytest.raises(ValueError):
        cal.expected_calibration_error(np.array([0.5]), np.array([1]), n_bins=n_bins)
    with pytest.raises(ValueError):
        cal.reliability_bins(np.array([0.5]), np.array([1]), n_bins=n_bins)
