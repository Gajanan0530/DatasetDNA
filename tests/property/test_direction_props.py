"""Property tests for datasetdna/models/direction.py (OWNER).

See docs/contracts/direction.md, sections 4 to 6.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from tests.owner import import_owner_module
from tests.relation_helpers import WIDTH, synthetic

pytestmark = pytest.mark.owner_pending
dm = import_owner_module("datasetdna.models.direction")
rm = import_owner_module("datasetdna.models.relation")

rows_st = hnp.arrays(
    dtype=np.float64,
    shape=st.tuples(st.integers(0, 6), st.just(WIDTH)),
    elements=st.one_of(st.floats(-5, 5, allow_nan=False), st.just(np.nan)),
)
# Multiples of 1/64, so 1 - p and 1 - threshold are exact.
dyadic_p = st.lists(st.integers(0, 64).map(lambda k: k / 64), max_size=20)
dyadic_t = st.integers(32, 64).map(lambda k: k / 64)


@pytest.fixture(scope="module")
def model() -> Any:
    x, edge, _ = synthetic(n_per_edge=30, seed=3)
    parents = x[[i for i, e in enumerate(edge) if e == "PARENT_OF"]]
    return dm.DirectionModel(seed=5).fit(parents, [True] * len(parents))


@settings(max_examples=30, deadline=None)
@given(rows_st)
def test_swap_flips_any_row(model: Any, x: np.ndarray) -> None:
    p = model.predict(x)
    assert p.shape == (x.shape[0],)
    assert np.all((p >= 0.0) & (p <= 1.0))
    np.testing.assert_allclose(model.predict(rm.swap_features(x)), 1.0 - p, atol=1e-12, rtol=0)


_MIRROR = {
    "A_IS_PARENT": "B_IS_PARENT",
    "B_IS_PARENT": "A_IS_PARENT",
    "UNDETERMINED": "UNDETERMINED",
}


@settings(max_examples=100, deadline=None)
@given(dyadic_p, dyadic_t)
def test_decide_mirrors(ps: list[float], t: float) -> None:
    p = np.array(ps, dtype=float)
    assert dm.decide(1.0 - p, t) == [_MIRROR[d] for d in dm.decide(p, t)]


@settings(max_examples=100, deadline=None)
@given(dyadic_p, dyadic_t, dyadic_t)
def test_higher_threshold_never_decides_more(ps: list[float], t1: float, t2: float) -> None:
    lo, hi = min(t1, t2), max(t1, t2)
    p = np.array(ps, dtype=float)
    d_lo, d_hi = dm.decide(p, lo), dm.decide(p, hi)
    for a, b in zip(d_lo, d_hi, strict=True):
        assert b == "UNDETERMINED" or b == a
