"""Property tests for datasetdna/index/lsh.py (OWNER). See docs/contracts/lsh.md."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.lsh_helpers import col, table
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
lsh = import_owner_module("datasetdna.index.lsh")

hash_sets = st.sets(st.integers(min_value=1, max_value=60), min_size=1, max_size=8)
tables_st = st.dictionaries(
    keys=st.sampled_from([f"t{i}" for i in range(8)]),
    values=st.lists(hash_sets, min_size=1, max_size=3),
    min_size=1,
    max_size=6,
)


def build(tables: dict[str, list[set[int]]], order: list[str]) -> Any:
    index = lsh.CandidateIndex()
    for tid in order:
        index.add(tid, table(*(col(f"c{i}", sorted(h)) for i, h in enumerate(tables[tid]))))
    return index


def as_tuples(suspects: list[Any]) -> list[tuple[str, float, int]]:
    return [(s.table_id, s.score, s.n_columns_hit) for s in suspects]


@settings(max_examples=60, deadline=None)
@given(tables=tables_st, query=st.lists(hash_sets, min_size=1, max_size=3), data=st.data())
def test_insertion_order_does_not_matter(
    tables: dict[str, list[set[int]]], query: list[set[int]], data: st.DataObject
) -> None:
    order = sorted(tables)
    shuffled = data.draw(st.permutations(order))
    a, b = build(tables, order), build(tables, list(shuffled))
    q = table(*(col(f"q{i}", sorted(h)) for i, h in enumerate(query)))
    assert as_tuples(a.query(q, limit=100)) == as_tuples(b.query(q, limit=100))
    assert a.n_columns == b.n_columns
    for h in range(1, 61):
        assert a.document_frequency(h) == b.document_frequency(h)


@settings(max_examples=60, deadline=None)
@given(tables=tables_st, query=st.lists(hash_sets, min_size=1, max_size=3), data=st.data())
def test_add_then_remove_equals_never_added(
    tables: dict[str, list[set[int]]], query: list[set[int]], data: st.DataObject
) -> None:
    order = sorted(tables)
    extra = data.draw(st.lists(hash_sets, min_size=1, max_size=3))
    index = build(tables, order)
    index.add("extra", table(*(col(f"c{i}", sorted(h)) for i, h in enumerate(extra))))
    index.remove("extra")
    clean = build(tables, order)
    q = table(*(col(f"q{i}", sorted(h)) for i, h in enumerate(query)))
    assert as_tuples(index.query(q, limit=100)) == as_tuples(clean.query(q, limit=100))
    assert len(index) == len(clean)


@settings(max_examples=60, deadline=None)
@given(tables=tables_st)
def test_self_match_is_the_top_score(tables: dict[str, list[set[int]]]) -> None:
    index = build(tables, sorted(tables))
    for tid, cols in tables.items():
        sk = table(*(col(f"c{i}", sorted(h)) for i, h in enumerate(cols)))
        got = index.query(sk, limit=100)
        top = max(s.score for s in got)
        mine = next(s for s in got if s.table_id == tid)
        assert mine.score == pytest.approx(float(len(cols)), abs=1e-9)
        assert mine.score >= top - 1e-9


@settings(max_examples=60, deadline=None)
@given(tables=tables_st, query=st.lists(hash_sets, min_size=1, max_size=3), data=st.data())
def test_query_column_order_does_not_change_the_tables(
    tables: dict[str, list[set[int]]], query: list[set[int]], data: st.DataObject
) -> None:
    index = build(tables, sorted(tables))
    q1 = table(*(col(f"q{i}", sorted(h)) for i, h in enumerate(query)))
    perm = data.draw(st.permutations(list(range(len(query)))))
    q2 = table(*(col(f"q{i}", sorted(query[i])) for i in perm))
    a = {s.table_id: s for s in index.query(q1, limit=100)}
    b = {s.table_id: s for s in index.query(q2, limit=100)}
    assert set(a) == set(b)
    for tid in a:
        assert a[tid].n_columns_hit == b[tid].n_columns_hit
        assert a[tid].score == pytest.approx(b[tid].score, abs=1e-9)


@settings(max_examples=60, deadline=None)
@given(tables=tables_st, query=st.lists(hash_sets, min_size=1, max_size=3))
def test_results_are_sorted_positive_and_scores_bounded(
    tables: dict[str, list[set[int]]], query: list[set[int]]
) -> None:
    index = build(tables, sorted(tables))
    got = index.query(table(*(col(f"q{i}", sorted(h)) for i, h in enumerate(query))), limit=100)
    keys = [(-s.score, s.table_id) for s in got]
    assert keys == sorted(keys)
    for s in got:
        assert 0 < s.score <= len(query) + 1e-9
        assert 1 <= s.n_columns_hit <= len(query)
