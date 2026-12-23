"""Property tests for datasetdna/models/train.py (OWNER).

See docs/contracts/train.md, section 5.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
tr = import_owner_module("datasetdna.models.train")
dm = import_owner_module("datasetdna.models.direction")

chances = st.lists(st.integers(0, 64).map(lambda k: k / 64), min_size=1, max_size=40)
budgets = st.integers(0, 20).map(lambda k: k / 20)


def _abstain(p: np.ndarray, t: float) -> float:
    return float(sum(d == "UNDETERMINED" for d in dm.decide(p, t)) / len(p))


@settings(max_examples=150, deadline=None)
@given(chances, budgets)
def test_threshold_is_the_highest_within_budget(ps: list[float], budget: float) -> None:
    p = np.array(ps)
    t = tr.choose_threshold(p, max_abstain=budget)
    assert t in tr.THRESHOLDS
    if _abstain(p, t) <= budget:
        higher = [u for u in tr.THRESHOLDS if u > t]
        assert all(_abstain(p, u) > budget for u in higher)
    else:
        # Fallback: nothing qualifies, so 0.5 is returned.
        assert t == 0.5
        assert all(_abstain(p, u) > budget for u in tr.THRESHOLDS)
