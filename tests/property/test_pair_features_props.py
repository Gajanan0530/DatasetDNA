"""Property tests for datasetdna/features/pair_features.py (OWNER).

See docs/contracts/pair_features.md, section 8.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module
from tests.pair_feature_helpers import EXPECTED_NAMES, aligned, named, rename, rows, tbl

pytestmark = pytest.mark.owner_pending
pf = import_owner_module("datasetdna.features.pair_features")

POOL = 60  # small hash pool, so columns of the two tables often overlap


@st.composite
def table_st(draw: Any, prefix: str) -> Any:
    n_cols = draw(st.integers(min_value=0, max_value=5))
    cols = []
    seen: set[tuple[int, ...]] = set()
    for i in range(n_cols):
        hashes = tuple(sorted(draw(st.sets(st.integers(1, POOL), min_size=1, max_size=15))))
        if hashes in seen:  # identical sketches would make names decide ties
            continue
        seen.add(hashes)
        cols.append(
            named(
                f"{prefix}{i}" if draw(st.booleans()) else f"s{i}",
                hashes,
                null_rate=draw(st.sampled_from([0.0, 0.1, 0.3])),
                decimals=draw(st.sampled_from([None, 0, 2])),
            )
        )
    n_rows = draw(st.integers(min_value=0, max_value=5000))
    row_sketch = None
    if cols and draw(st.booleans()):
        names = [c.name for c in cols]
        records = draw(
            st.lists(
                st.tuples(*[st.integers(1, 5) for _ in names]), min_size=0, max_size=6, unique=True
            )
        )
        row_sketch = rows(names, records)
    return tbl(*cols, n_rows=n_rows, row_sketch=row_sketch)


def same(x: float, y: float) -> bool:
    return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


@settings(max_examples=60, deadline=None)
@given(table_st("a"), table_st("b"))
def test_keys_and_finite_values(a: Any, b: Any) -> None:
    out = pf.pair_features(a, b, *aligned(a, b))
    assert tuple(out) == EXPECTED_NAMES
    for name, value in out.items():
        assert isinstance(value, float), name
        assert not math.isinf(value), name


@settings(max_examples=60, deadline=None)
@given(table_st("a"), table_st("b"))
def test_swap_swaps_blocks_and_flips_diffs(a: Any, b: Any) -> None:
    ab, ba = aligned(a, b)
    out = pf.pair_features(a, b, ab, ba)
    back = pf.pair_features(b, a, ba, ab)
    for name in EXPECTED_NAMES:
        if name.startswith("ab_"):
            assert same(back[name], out["ba_" + name[3:]]), name
        elif name.startswith("ba_"):
            assert same(back[name], out["ab_" + name[3:]]), name
        elif name.startswith("diff_"):
            assert same(back[name], -out[name]), name
        else:
            assert same(back[name], out[name]), name


@settings(max_examples=60, deadline=None)
@given(table_st("a"), table_st("b"), st.randoms(use_true_random=False))
def test_column_order_does_not_matter(a: Any, b: Any, rnd: Any) -> None:
    out = pf.pair_features(a, b, *aligned(a, b))
    a2 = dataclasses.replace(a, columns=tuple(rnd.sample(a.columns, len(a.columns))))
    b2 = dataclasses.replace(b, columns=tuple(rnd.sample(b.columns, len(b.columns))))
    out2 = pf.pair_features(a2, b2, *aligned(a2, b2))
    for name in EXPECTED_NAMES:
        assert same(out[name], out2[name]), name


@settings(max_examples=60, deadline=None)
@given(table_st("a"), table_st("b"))
def test_renaming_changes_only_name_features(a: Any, b: Any) -> None:
    names = sorted({c.name for c in a.columns} | {c.name for c in b.columns})
    fresh = {n: f"zz{i:02d}" for i, n in enumerate(reversed(names))}

    def rename_rows(t: Any) -> Any:
        if t.rows is None:
            return t
        return dataclasses.replace(
            t,
            rows=dataclasses.replace(
                t.rows,
                columns=tuple(fresh[c] for c in t.rows.columns),
                anchor_columns=tuple(fresh[c] for c in t.rows.anchor_columns),
            ),
        )

    a2 = rename_rows(rename(a, fresh))
    b2 = rename_rows(rename(b, fresh))
    out = pf.pair_features(a, b, *aligned(a, b))
    out2 = pf.pair_features(a2, b2, *aligned(a2, b2))
    for name in EXPECTED_NAMES:
        if dict(pf.FEATURE_GROUPS)[name] != "names":
            assert same(out[name], out2[name]), name


@settings(max_examples=40, deadline=None)
@given(st.lists(st.integers(1, 10_000), min_size=1, max_size=4, unique=True))
def test_self_pair(starts: list[int]) -> None:
    # Columns built from disjoint blocks of values, so they share no values with each other.
    cols = [named(f"c{i}", range(s * 100, s * 100 + 20 + i)) for i, s in enumerate(starts)]
    t = tbl(*cols, n_rows=500)
    ab, ba = aligned(t, t)
    out = pf.pair_features(t, t, ab, ba)
    assert out["ab_containment_wmean"] == pytest.approx(1.0)
    assert out["ab_share_exact"] == pytest.approx(1.0)
    assert out["ab_share_new"] == 0.0
    assert out["ab_share_dropped"] == 0.0
    assert out["ab_row_ratio"] == pytest.approx(1.0)
    assert out["name_jaccard"] == pytest.approx(1.0)
    for name in EXPECTED_NAMES:
        if name.startswith("diff_") and not math.isnan(out[name]):
            assert out[name] == pytest.approx(0.0), name
