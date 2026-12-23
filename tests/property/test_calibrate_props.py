"""Property tests for datasetdna/models/calibrate.py (OWNER).

See docs/contracts/calibrate.md, sections 4 to 6.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
cal = import_owner_module("datasetdna.models.calibrate")

pairs_st = st.lists(
    st.tuples(st.floats(0.0, 1.0, allow_nan=False), st.integers(0, 1)),
    min_size=1,
    max_size=60,
)


@pytest.fixture(scope="module")
def sym() -> Any:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.0, 1.0, 3000)
    y = (rng.random(3000) < p).astype(int)
    return cal.PlattCalibrator(symmetric=True).fit(p, y)


@settings(max_examples=150, deadline=None)
@given(pairs_st, st.integers(1, 20))
def test_metrics_in_range_and_consistent(pairs: list[tuple[float, int]], n_bins: int) -> None:
    p = np.array([a for a, _ in pairs])
    y = np.array([b for _, b in pairs])
    ece = cal.expected_calibration_error(p, y, n_bins=n_bins)
    brier = cal.brier_score(p, y)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 1.0
    bins = cal.reliability_bins(p, y, n_bins=n_bins)
    assert len(bins) == n_bins
    assert sum(b.count for b in bins) == len(p)
    from_bins = sum(b.count / len(p) * abs(b.frac_pos - b.mean_p) for b in bins if b.count)
    assert ece == pytest.approx(from_bins, abs=1e-12)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=1, max_size=40))
def test_symmetric_mirrors_and_rises(sym: Any, ps: list[float]) -> None:
    p = np.array(ps)
    out = sym.transform(p)
    np.testing.assert_allclose(sym.transform(1.0 - p), 1.0 - out, atol=1e-12, rtol=0)
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(out[order]) >= -1e-15)
