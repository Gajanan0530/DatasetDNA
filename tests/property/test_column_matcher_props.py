"""Property tests for datasetdna/align/column_matcher.py (OWNER).

See docs/contracts/column_matcher.md.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
from typing import Any

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tests.lsh_helpers import table
from tests.owner import import_owner_module
from tests.transform_helpers import BASE_Q, CATEGORICAL, NUMERIC, col

pytestmark = pytest.mark.owner_pending
cm = import_owner_module("datasetdna.align.column_matcher")

NAMES = [f"col{i}" for i in range(8)]
hash_sets = st.sets(st.integers(min_value=1, max_value=40), min_size=1, max_size=12)
quantile_st = st.one_of(
    st.none(),
    st.tuples(
        st.sampled_from([1.0, 1.005, 2.0, -0.5, 0.04]),
        st.sampled_from([0.0, 3.0, -2.0]),
    ).map(lambda ab: tuple(ab[0] * q + ab[1] for q in BASE_Q)),
)


@st.composite
def column_st(draw: Any, name: str) -> Any:
    hashes = sorted(draw(hash_sets))
    if draw(st.booleans()):
        return col(
            hashes,
            name=name,
            kind=NUMERIC,
            decimals=draw(st.sampled_from([None, 0, 3])),
            quantiles=draw(quantile_st),
            null_rate=draw(st.sampled_from([0.0, 0.1])),
        )
    return col(
        hashes,
        name=name,
        kind=CATEGORICAL,
        decimals=None,
        null_rate=draw(st.sampled_from([0.0, 0.1])),
    )


@st.composite
def table_st(draw: Any, max_cols: int = 4) -> Any:
    n = draw(st.integers(min_value=0, max_value=max_cols))
    names = draw(st.permutations(NAMES))[:n]
    return table(*(draw(column_st(name)) for name in names))


floors = st.floats(min_value=0.05, max_value=1.0)


def floored_matrix(child: Any, parent: Any, floor: float) -> list[list[float]]:
    out = []
    for c in child.columns:
        row = []
        for p in parent.columns:
            s = cm.pair_score(c, p)[0]
            row.append(s if s >= floor else 0.0)
        out.append(row)
    return out


def brute_force_best(m: list[list[float]]) -> float:
    n = len(m)
    k = len(m[0]) if m else 0
    size = max(n, k)
    if size == 0:
        return 0.0
    padded = [[m[i][j] if i < n and j < k else 0.0 for j in range(size)] for i in range(size)]
    return max(
        sum(padded[i][perm[i]] for i in range(size)) for perm in itertools.permutations(range(size))
    )


def distinct_content(t: Any) -> bool:
    keys = [repr(dataclasses.replace(c, name="")) for c in t.columns]
    return len(set(keys)) == len(keys)


@settings(max_examples=200, deadline=None)
@given(table_st(), table_st(), floors)
def test_partition_and_scores(child: Any, parent: Any, floor: float) -> None:
    al = cm.match_columns(child, parent, floor=floor)
    child_names = sorted(c.name for c in child.columns)
    parent_names = sorted(c.name for c in parent.columns)
    assert sorted([p.child for p in al.pairs] + list(al.new)) == child_names
    assert sorted([p.parent for p in al.pairs] + list(al.dropped)) == parent_names
    assert [p.child for p in al.pairs] == sorted(p.child for p in al.pairs)
    assert list(al.new) == sorted(al.new)
    assert list(al.dropped) == sorted(al.dropped)
    cols_c = {c.name: c for c in child.columns}
    cols_p = {c.name: c for c in parent.columns}
    for p in al.pairs:
        assert p.score >= floor
        score, res = cm.pair_score(cols_c[p.child], cols_p[p.parent])
        assert p.score == score
        assert p.transform == res
        assert p.transform.kind != "unknown"


@settings(max_examples=200, deadline=None)
@given(table_st(), table_st(), floors)
def test_assignment_is_optimal(child: Any, parent: Any, floor: float) -> None:
    al = cm.match_columns(child, parent, floor=floor)
    best = brute_force_best(floored_matrix(child, parent, floor))
    assert sum(p.score for p in al.pairs) == pytest.approx(best)


@settings(max_examples=150, deadline=None)
@given(table_st(), table_st(), st.randoms(use_true_random=False))
def test_column_order_does_not_matter(child: Any, parent: Any, rnd: Any) -> None:
    cols_c, cols_p = list(child.columns), list(parent.columns)
    rnd.shuffle(cols_c)
    rnd.shuffle(cols_p)
    shuffled_c = dataclasses.replace(child, columns=tuple(cols_c))
    shuffled_p = dataclasses.replace(parent, columns=tuple(cols_p))
    assert cm.match_columns(shuffled_c, shuffled_p) == cm.match_columns(child, parent)


@settings(max_examples=150, deadline=None)
@given(table_st(), table_st(), st.permutations([f"new{i}" for i in range(8)]))
def test_renaming_does_not_change_pairs(child: Any, parent: Any, new_names: list[str]) -> None:
    assume(distinct_content(child) and distinct_content(parent))
    rename = {c.name: new_names[i] for i, c in enumerate(child.columns)}
    renamed = dataclasses.replace(
        child,
        columns=tuple(dataclasses.replace(c, name=rename[c.name]) for c in child.columns),
    )
    before = {(rename[p.child], p.parent, p.score) for p in cm.match_columns(child, parent).pairs}
    after = {(p.child, p.parent, p.score) for p in cm.match_columns(renamed, parent).pairs}
    assert before == after


@settings(max_examples=150, deadline=None)
@given(table_st(), table_st())
def test_deterministic_and_inputs_unchanged(child: Any, parent: Any) -> None:
    before = (copy.deepcopy(child), copy.deepcopy(parent))
    first = cm.match_columns(child, parent)
    second = cm.match_columns(child, parent)
    assert first == second
    assert (child, parent) == before


@settings(max_examples=100, deadline=None)
@given(st.lists(hash_sets, min_size=1, max_size=4))
def test_self_match_with_disjoint_columns(sets: list[set[int]]) -> None:
    # Shift each column into its own hash range so no two columns share a value.
    cols = [
        col(sorted(h + 1000 * i for h in s), name=NAMES[i], kind=NUMERIC, quantiles=None)
        for i, s in enumerate(sets)
    ]
    t = table(*cols)
    al = cm.match_columns(t, t)
    assert {p.child: p.parent for p in al.pairs} == {c.name: c.name for c in cols}
    assert all(p.score == 1.0 and p.transform.kind == "exact" for p in al.pairs)
