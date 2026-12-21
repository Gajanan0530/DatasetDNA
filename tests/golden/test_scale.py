"""Golden scale test (spec): with 1,000 unrelated generated tables in the index, A is
still among the top K suspects of B and of D. Takes about two minutes."""

from __future__ import annotations

import pandas as pd

from tests.owner import import_owner_module

import_owner_module("datasetdna.canonical.canonicalize")
import_owner_module("datasetdna.fingerprint.table_sketch")
import_owner_module("datasetdna.index.lsh")

from eval import scale_test as st  # noqa: E402


def test_generated_tables_are_seeded() -> None:
    pd.testing.assert_frame_equal(st.generated_table(42), st.generated_table(42))
    assert not st.generated_table(42).equals(st.generated_table(43))


def test_parent_found_among_1000_unrelated_tables() -> None:
    out = st.run_scale(1_000)
    assert out["n_tables"] == 1_005
    assert out["A_found_for_B"], out
    assert out["A_found_for_D"], out
    assert out["comparisons_avoided"] >= 0.99
