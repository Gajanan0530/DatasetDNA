"""Property tests for datasetdna/align/transforms.py (OWNER). See docs/contracts/transforms.md."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module
from tests.transform_helpers import BOOLEAN, CATEGORICAL, NUMERIC, TEXT, col, vs

pytestmark = pytest.mark.owner_pending
tr = import_owner_module("datasetdna.align.transforms")

PARAM_FIELDS = {"ROUNDED": ("step",), "SCALED": ("factor", "offset"), "BINNED": ("n_bins",)}

hash_sets = st.sets(st.integers(min_value=1, max_value=80), max_size=30)
finite = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
quantiles_st = st.one_of(
    st.none(),
    st.just(()),
    st.lists(finite, min_size=19, max_size=19).map(lambda xs: tuple(sorted(xs))),
)
steps_st = st.sampled_from([0.01, 0.1, 1.0, 2.0, 5.0, 10.0, 100.0])


@st.composite
def column_st(draw: Any) -> Any:
    hashes = sorted(draw(hash_sets))
    kind = draw(st.sampled_from([NUMERIC, NUMERIC, CATEGORICAL, TEXT, BOOLEAN]))
    numeric = kind == NUMERIC
    levels: list[tuple[float, Any]] = []
    if numeric:
        for step in sorted(draw(st.sets(steps_st, max_size=4))):
            levels.append((step, vs(sorted(draw(hash_sets)))))
    return col(
        hashes,
        kind=kind,
        null_rate=draw(st.floats(min_value=0.0, max_value=1.0)),
        decimals=draw(st.one_of(st.none(), st.integers(0, 6))) if numeric else None,
        quantiles=draw(quantiles_st) if numeric else None,
        rounded=levels,
    )


floors = st.floats(min_value=0.01, max_value=1.0)


def check_result(res: Any, floor: float) -> None:
    kinds = tr.TransformKind
    assert set(res.scores) == set(tr.DETECTORS)
    assert kinds.UNKNOWN not in res.scores
    for value in res.scores.values():
        assert 0.0 <= value <= 1.0
    best = max(res.scores.values())
    assert (res.kind == kinds.UNKNOWN) == (best < floor)
    if res.kind == kinds.UNKNOWN:
        assert res.score == pytest.approx(best)
    else:
        assert res.score == res.scores[res.kind] == best
        # Ties go to the earliest kind in DETECTORS.
        first = next(k for k in tr.DETECTORS if res.scores[k] == best)
        assert res.kind == first
    allowed = PARAM_FIELDS.get(res.kind.name, ())
    for field in ("step", "factor", "offset", "n_bins"):
        if field not in allowed:
            assert getattr(res, field) is None, field
    if res.kind == kinds.SCALED:
        assert res.factor is not None and res.offset is not None
    if res.kind == kinds.BINNED:
        assert isinstance(res.n_bins, int) and res.n_bins >= 2


@settings(max_examples=300, deadline=None)
@given(column_st(), column_st(), floors)
def test_result_invariants(child: Any, parent: Any, floor: float) -> None:
    check_result(tr.detect_transform(child, parent, floor=floor), floor)


@settings(max_examples=150, deadline=None)
@given(column_st(), column_st())
def test_inputs_unchanged_and_deterministic(child: Any, parent: Any) -> None:
    before = (copy.deepcopy(child), copy.deepcopy(parent))
    first = tr.detect_transform(child, parent)
    second = tr.detect_transform(child, parent)
    assert (child, parent) == before
    assert first == second


@settings(max_examples=150, deadline=None)
@given(column_st())
def test_self_is_exact(column: Any) -> None:
    res = tr.detect_transform(column, column)
    if column.exact.n_distinct > 0:
        assert res.kind == tr.TransformKind.EXACT
        assert res.score == 1.0
    else:
        assert res.scores[tr.TransformKind.EXACT] == 0.0


@settings(max_examples=150, deadline=None)
@given(column_st(), column_st(), st.randoms(use_true_random=False))
def test_level_order_does_not_matter(child: Any, parent: Any, rnd: Any) -> None:
    levels = list(parent.rounded)
    rnd.shuffle(levels)
    shuffled = dataclasses.replace(parent, rounded=tuple(levels))
    assert tr.detect_transform(child, parent) == tr.detect_transform(child, shuffled)


@settings(max_examples=150, deadline=None)
@given(column_st(), column_st())
def test_detectors_match_result_scores(child: Any, parent: Any) -> None:
    kinds = tr.TransformKind
    res = tr.detect_transform(child, parent)
    assert res.scores[kinds.EXACT] == tr.score_exact(child, parent)
    assert res.scores[kinds.ROUNDED] == tr.score_rounded(child, parent)[0]
    assert res.scores[kinds.SCALED] == tr.score_scaled(child, parent)[0]
    assert res.scores[kinds.BINNED] == tr.score_binned(child, parent)[0]
    assert res.scores[kinds.RECODED] == tr.score_recoded(child, parent)


@settings(max_examples=150, deadline=None)
@given(
    st.lists(finite, min_size=1, max_size=25),
    st.lists(finite, min_size=1, max_size=25),
)
def test_quantile_fit_r2_in_range(c: list[float], p: list[float]) -> None:
    n = min(len(c), len(p))
    fit = tr.quantile_fit(tuple(c[:n]), tuple(p[:n]))
    if fit is not None:
        assert 0.0 <= fit[2] <= 1.0


@settings(max_examples=150, deadline=None)
@given(
    st.sets(st.integers(1, 500), min_size=1, max_size=60),
    st.sets(st.integers(1, 500), min_size=1, max_size=60),
    st.integers(1, 40),
    st.integers(1, 40),
)
def test_containment_in_range_and_cut_rule(a: set[int], b: set[int], ka: int, kb: int) -> None:
    cs = import_owner_module("datasetdna.fingerprint.column_sketch")
    sa = vs(sorted(a)[:ka], k=ka, n_distinct=len(a))
    sb = vs(sorted(b)[:kb], k=kb, n_distinct=len(b))
    got = tr.containment(sa, sb)
    assert 0.0 <= got <= 1.0
    k = min(ka, kb)
    cut_a = vs(sorted(a)[:k], k=k, n_distinct=len(a))
    cut_b = vs(sorted(b)[:k], k=k, n_distinct=len(b))
    assert got == cs.estimate_containment(cut_a, cut_b)
