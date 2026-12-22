"""Property tests for datasetdna/models/relation.py (OWNER).

See docs/contracts/relation.md, sections 3 and 6.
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
rm = import_owner_module("datasetdna.models.relation")

rows_st = hnp.arrays(
    dtype=np.float64,
    shape=st.tuples(st.integers(0, 6), st.just(WIDTH)),
    elements=st.one_of(st.floats(-5, 5, allow_nan=False), st.just(np.nan)),
)


@pytest.fixture(scope="module")
def model() -> Any:
    x, edge, labels = synthetic(n_per_edge=20, seed=1)
    return rm.RelationModel(seed=5).fit(x, edge, labels)


@settings(max_examples=60, deadline=None)
@given(rows_st)
def test_swap_is_an_involution(x: np.ndarray) -> None:
    np.testing.assert_array_equal(rm.swap_features(rm.swap_features(x)), x)


@settings(max_examples=30, deadline=None)
@given(rows_st)
def test_predictions_are_order_free_and_valid(model: Any, x: np.ndarray) -> None:
    a = model.predict(x)
    b = model.predict(rm.swap_features(x))
    np.testing.assert_array_equal(a.p_edge, b.p_edge)
    np.testing.assert_array_equal(a.p_labels, b.p_labels)
    assert np.all((a.p_edge >= 0) & (a.p_edge <= 1))
    assert np.all((a.p_labels >= 0) & (a.p_labels <= 1))
    if x.shape[0]:
        np.testing.assert_allclose(a.p_edge.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(a.p_related, 1.0 - a.p_edge[:, 2])
