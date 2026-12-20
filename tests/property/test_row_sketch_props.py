"""Property tests for the row sketch (OWNER): invariants 1, 3, 4, 5 of contracts/row_sketch.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
rs = import_owner_module("datasetdna.fingerprint.row_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"
samplings = st.sampled_from([rs.RowSampling.RATE, rs.RowSampling.BOTTOM])


@st.composite
def tables(draw: st.DrawFn) -> pd.DataFrame:
    n = draw(st.integers(min_value=60, max_value=150))
    seed = draw(st.integers(min_value=0, max_value=10_000))
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 5_000, n).astype("float64")
    x[rng.random(n) < 0.1] = np.nan
    return pd.DataFrame(
        {
            "x": x,
            "y": np.round(rng.normal(0, 100, n), 1),
            "label": rng.choice(["p", "q", "r"], n),
            "flag": rng.integers(0, 2, n),
        }
    )


@given(tables(), st.randoms(use_true_random=False), samplings, st.integers(0, 80))
def test_row_order_free(df: pd.DataFrame, rnd: object, sampling: object, cap: int) -> None:
    perm = list(range(len(df)))
    rnd.shuffle(perm)  # type: ignore[attr-defined]
    a = rs.sketch_rows(canon.canonicalize(df), salt=SALT, sampling=sampling, max_rows=cap)
    b = rs.sketch_rows(
        canon.canonicalize(df.iloc[perm].reset_index(drop=True)),
        salt=SALT,
        sampling=sampling,
        max_rows=cap,
    )
    assert a == b


@given(tables(), st.integers(1, 80), samplings)
def test_threshold_rule(df: pd.DataFrame, cap: int, sampling: object) -> None:
    sk = rs.sketch_rows(
        canon.canonicalize(df), salt=SALT, sampling=sampling, rate=0.5, max_rows=cap
    )
    assert len(sk.rows) <= cap
    assert all(r.score <= sk.threshold for r in sk.rows)
    keys = [(r.score, r.exact, r.coarse) for r in sk.rows]
    assert keys == sorted(keys)


@given(
    tables(),
    st.floats(min_value=0.2, max_value=0.9),
    st.sets(st.sampled_from(["y", "label", "flag"]), max_size=2),
    st.integers(0, 10_000),
    samplings,
)
def test_row_subset_with_dropped_columns_is_found(
    df: pd.DataFrame, frac: float, drop: set[str], seed: int, sampling: object
) -> None:
    parent = rs.sketch_rows(canon.canonicalize(df), salt=SALT, sampling=sampling)
    child_df = df.sample(frac=frac, random_state=seed).drop(columns=sorted(drop))
    child = rs.sketch_rows(canon.canonicalize(child_df.reset_index(drop=True)), salt=SALT)
    child_s = rs.sketch_rows(
        canon.canonicalize(child_df.reset_index(drop=True)), salt=SALT, sampling=sampling
    )
    for c in (child, child_s):
        t = min(c.threshold, parent.threshold)
        if any(r.score <= t for r in c.rows):
            column_map = {name: name for name in c.columns}
            assert rs.estimate_row_containment(c, parent, column_map) == 1.0
