"""Property tests for the column sketch (OWNER): invariants 1-7 of contracts/column_sketch.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"
hash_sets = st.sets(st.integers(min_value=1, max_value=2**64 - 1), max_size=60)
ks = st.integers(min_value=1, max_value=40)
methods = st.sampled_from([cs.SketchMethod.MINHASH, cs.SketchMethod.BOTTOMK])


def arr(values: set[int] | list[int]) -> np.ndarray:
    return np.array(sorted(values), dtype=np.uint64)


@given(hash_sets, hash_sets, ks)
def test_minhash_merges(a: set[int], b: set[int], k: int) -> None:
    sa, sb = cs.minhash_signature(arr(a), k), cs.minhash_signature(arr(b), k)
    union = cs.minhash_signature(arr(a | b), k)
    assert union == tuple(min(x, y) for x, y in zip(sa, sb, strict=True))


@given(hash_sets, hash_sets, ks)
def test_bottom_k_merges(a: set[int], b: set[int], k: int) -> None:
    merged = set(cs.bottom_k(arr(a), k)) | set(cs.bottom_k(arr(b), k))
    assert cs.bottom_k(arr(a | b), k) == cs.bottom_k(arr(merged), k)
    assert cs.bottom_k(arr(a | b), k) == tuple(sorted(a | b)[:k])


@given(hash_sets, hash_sets, methods, ks)
def test_estimates_in_range_and_jaccard_symmetric(
    a: set[int], b: set[int], method: object, k: int
) -> None:
    va, vb = cs.value_sketch(arr(a), method, k), cs.value_sketch(arr(b), method, k)
    for v in (cs.estimate_containment(va, vb), cs.estimate_jaccard(va, vb)):
        assert 0.0 <= v <= 1.0
    assert cs.estimate_jaccard(va, vb) == cs.estimate_jaccard(vb, va)


@given(hash_sets, hash_sets)
def test_complete_bottom_k_is_exact(a: set[int], b: set[int]) -> None:
    k = 64  # both sets have at most 60 values, so both sketches are complete
    va = cs.value_sketch(arr(a), cs.SketchMethod.BOTTOMK, k)
    vb = cs.value_sketch(arr(b), cs.SketchMethod.BOTTOMK, k)
    shared = len(a & b)
    assert cs.estimate_containment(va, vb) == (shared / len(a) if a and b else 0.0)
    assert cs.estimate_jaccard(va, vb) == (shared / len(a | b) if a and b else 0.0)


@given(st.sets(st.integers(1, 2**64 - 1), min_size=1, max_size=200), methods, ks)
def test_identical_sets_estimate_one(a: set[int], method: object, k: int) -> None:
    va = cs.value_sketch(arr(a), method, k)
    assert cs.estimate_containment(va, va) == 1.0
    assert cs.estimate_jaccard(va, va) == 1.0


@given(
    st.lists(st.one_of(st.none(), st.integers(-500, 500)), min_size=3, max_size=60),
    st.lists(st.sampled_from(["Paris", "AB-1", "x y", "東京", None]), min_size=3, max_size=60),
    st.randoms(use_true_random=False),
    methods,
)
def test_sketch_column_is_row_order_free(
    nums: list[int | None], texts: list[str | None], rnd: object, method: object
) -> None:
    n = min(len(nums), len(texts))
    df = pd.DataFrame(
        {
            "num": pd.Series([None if v is None else v / 4 for v in nums[:n]], dtype="float64"),
            "txt": pd.Series(texts[:n], dtype="string"),
        }
    )
    perm = list(range(n))
    rnd.shuffle(perm)  # type: ignore[attr-defined]
    base, shuffled = canon.canonicalize(df), canon.canonicalize(df.iloc[perm])
    for col_info, col_info_s in zip(base.columns, shuffled.columns, strict=True):
        if not col_info.kept:
            continue
        a = cs.sketch_column(base.data[col_info.name], col_info, salt=SALT, method=method, k=16)
        b = cs.sketch_column(
            shuffled.data[col_info_s.name], col_info_s, salt=SALT, method=method, k=16
        )
        assert a == b
