"""Property tests for eval/metrics.py (OWNER). See docs/contracts/metrics.md."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
mt = import_owner_module("eval.metrics")

pairs = st.integers(0, 40).flatmap(
    lambda n: st.tuples(
        st.lists(st.booleans(), min_size=n, max_size=n),
        st.lists(st.booleans(), min_size=n, max_size=n),
    )
)


@settings(max_examples=150, deadline=None)
@given(pairs)
def test_counts_add_up_and_scores_in_range(yp: tuple[list[bool], list[bool]]) -> None:
    y, p = np.array(yp[0], dtype=bool), np.array(yp[1], dtype=bool)
    s = mt.binary_scores(y, p)
    assert s.tp + s.fp + s.fn + s.tn == s.n == len(y)
    assert s.tp + s.fn == s.positives and s.tp + s.fp == s.predicted
    for v in (s.precision, s.recall, s.f1):
        assert v is None or 0.0 <= v <= 1.0


@settings(max_examples=150, deadline=None)
@given(pairs)
def test_f1_is_harmonic_mean_when_both_defined(yp: tuple[list[bool], list[bool]]) -> None:
    s = mt.binary_scores(np.array(yp[0], dtype=bool), np.array(yp[1], dtype=bool))
    if s.precision is not None and s.recall is not None:
        if s.precision + s.recall == 0:
            assert s.f1 == 0.0
        else:
            hm = 2 * s.precision * s.recall / (s.precision + s.recall)
            assert s.f1 == pytest.approx(hm)


@settings(max_examples=150, deadline=None)
@given(pairs)
def test_swapping_truth_and_prediction_swaps_precision_and_recall(
    yp: tuple[list[bool], list[bool]],
) -> None:
    y, p = np.array(yp[0], dtype=bool), np.array(yp[1], dtype=bool)
    s, t = mt.binary_scores(y, p), mt.binary_scores(p, y)
    assert s.precision == t.recall and s.recall == t.precision and s.f1 == t.f1


@settings(max_examples=100, deadline=None)
@given(st.lists(st.sampled_from(["A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED"]), max_size=40))
def test_direction_against_all_a(decisions: list[str]) -> None:
    d = mt.direction_scores(decisions, ["A_IS_PARENT"] * len(decisions))
    assert d.decided == sum(x != "UNDETERMINED" for x in decisions)
    assert d.correct == decisions.count("A_IS_PARENT")
    if d.decided:
        assert d.accuracy == pytest.approx(d.correct / d.decided)
    if decisions:
        assert d.abstain_rate == pytest.approx(1 - d.decided / d.n)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.integers(0, 4), min_size=1, max_size=30),
    st.integers(0, 2**31 - 1),
    st.floats(0.5, 0.99),
)
def test_bootstrap_interval_is_ordered_and_brackets_constant(
    group_ids: list[int], seed: int, level: float
) -> None:
    groups = [f"g{g}" for g in group_ids]
    values = np.linspace(0.0, 1.0, len(groups))
    got = mt.group_bootstrap(
        lambda idx: float(values[idx].mean()), groups, seed=seed, n_boot=50, level=level
    )
    assert got.low is not None and got.high is not None
    assert got.low <= got.high
    assert got.low >= 0.0 and got.high <= 1.0
    const = mt.group_bootstrap(lambda idx: 0.3, groups, seed=seed, n_boot=20, level=level)
    assert const.low == const.high == const.estimate == 0.3
