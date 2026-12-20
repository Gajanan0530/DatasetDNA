"""Property tests for the table sketch (OWNER): invariants 1 and 4 of contracts/table_sketch.md."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"
presets = st.sampled_from(["D1", "D2", "D3"])


@st.composite
def frames(draw: st.DrawFn) -> pd.DataFrame:
    n = draw(st.integers(min_value=30, max_value=120))
    rng = np.random.default_rng(draw(st.integers(0, 10_000)))
    return pd.DataFrame(
        {
            "a": rng.integers(0, 3_000, n),
            "b": np.round(rng.uniform(0, 50, n), 2),
            "c": rng.choice(["x", "y", "z", "w"], n),
            "d": [f"t{v}" for v in rng.integers(0, 400, n)],
        }
    )


@settings(max_examples=25)
@given(frames(), st.randoms(use_true_random=False), presets, st.integers(500, 40_000))
def test_order_free_and_budget_met_or_flagged(
    df: pd.DataFrame, rnd: object, preset: str, budget: int
) -> None:
    s = ts.FingerprintSettings(
        method=getattr(ts, preset).method,
        resolutions=getattr(ts, preset).resolutions,
        row_sampling=getattr(ts, preset).row_sampling,
        budget_bytes=budget,
    )
    rows = list(range(len(df)))
    cols = list(df.columns)
    rnd.shuffle(rows)  # type: ignore[attr-defined]
    rnd.shuffle(cols)  # type: ignore[attr-defined]
    a = ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=s)
    b = ts.sketch_table(
        canon.canonicalize(df.iloc[rows][cols].reset_index(drop=True)), salt=SALT, settings=s
    )
    assert ts.fits_budget(a) != a.over_budget
    assert (a.k, a.max_levels, a.max_rows, a.over_budget) == (
        b.k,
        b.max_levels,
        b.max_rows,
        b.over_budget,
    )
    assert sorted(a.columns, key=lambda c: c.name) == sorted(b.columns, key=lambda c: c.name)
    if a.rows is not None and b.rows is not None:
        assert sorted(a.rows.columns) == sorted(b.rows.columns)
        assert len(a.rows.rows) == len(b.rows.rows)
        assert a.rows.threshold == b.rows.threshold
