"""Checks that the golden tables really have the lineage the spec says they have."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import (
    CITIES,
    N_A,
    N_B,
    N_D,
    GoldenExample,
    _round_to,
    build_golden,
    main,
    table_digest,
)


@pytest.fixture(scope="module")
def golden() -> GoldenExample:
    return build_golden()


def _sorted_rows(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].sort_values(cols).reset_index(drop=True)


def test_shapes_and_schemas(golden: GoldenExample) -> None:
    t = golden.tables
    assert t["A"].shape == (N_A, 4)
    assert list(t["A"].columns) == ["age", "income", "city", "bought"]
    assert set(t["B"].columns) == {"age", "income", "bought", "row_id"}
    assert t["B"].shape[0] == N_B
    assert list(t["D"].columns) == list(t["A"].columns)
    assert t["D"].shape[0] == N_D
    assert list(t["C"].columns) == list(t["A"].columns)
    assert set(t["E"].columns).isdisjoint(t["A"].columns)


def test_a_column_properties(golden: GoldenExample) -> None:
    a = golden.tables["A"]
    assert (a["income"] > 0).all()
    assert a["income"].dtype == np.int64
    assert set(a["city"].unique()) <= set(CITIES)
    assert a["city"].nunique() == len(CITIES)
    assert set(a["bought"].unique()) == {0, 1}


def test_b_is_sample_of_a_with_rounding_and_drop(golden: GoldenExample) -> None:
    a, b = golden.tables["A"], golden.tables["B"]
    expected = a.iloc[golden.b_source_rows].drop(columns=["city"]).copy()
    expected["income"] = _round_to(expected["income"], 1_000)
    cols = ["age", "income", "bought"]
    pd.testing.assert_frame_equal(_sorted_rows(b, cols), _sorted_rows(expected, cols))
    assert (b["income"] % 1_000 == 0).all()


def test_b_row_id_unique_and_rows_and_columns_shuffled(golden: GoldenExample) -> None:
    b = golden.tables["B"]
    assert b["row_id"].is_unique
    assert list(b.columns) != ["age", "income", "bought", "row_id"]
    # Rows are not in A's order: the age sequence differs from the sorted-source order.
    in_order = golden.tables["A"].iloc[golden.b_source_rows]["age"].to_numpy()
    assert not np.array_equal(b["age"].to_numpy(), in_order)


def test_d_is_sample_of_a_with_rounding(golden: GoldenExample) -> None:
    a, d = golden.tables["A"], golden.tables["D"]
    expected = a.iloc[golden.d_source_rows].copy()
    expected["income"] = _round_to(expected["income"], 500)
    cols = list(a.columns)
    pd.testing.assert_frame_equal(_sorted_rows(d, cols), _sorted_rows(expected, cols))
    assert (d["income"] % 500 == 0).all()


def test_b_d_overlap_recorded(golden: GoldenExample) -> None:
    overlap = np.intersect1d(golden.b_source_rows, golden.d_source_rows).size
    assert golden.truth["b_d_row_overlap"] == overlap
    assert 0 < overlap < N_D  # siblings share some, not all, rows
    assert not np.array_equal(np.sort(golden.b_source_rows)[:N_D], np.sort(golden.d_source_rows))


def test_c_is_a_false_friend(golden: GoldenExample) -> None:
    a, c = golden.tables["A"], golden.tables["C"]
    shared = a.merge(c, on=list(a.columns), how="inner")
    assert shared.empty, "C must not share any full row with A"


def test_truth_edges(golden: GoldenExample) -> None:
    truth = golden.truth
    assert truth["root"] == "A"
    parents = {(e["parent"], e["child"]) for e in truth["edges"] if e["type"] == "PARENT_OF"}
    assert parents == {("A", "B"), ("A", "D")}
    assert golden.upload_year["A"] < golden.upload_year["D"] < golden.upload_year["B"]


def test_deterministic_same_seed() -> None:
    g1, g2 = build_golden(), build_golden()
    for name in g1.tables:
        assert table_digest(g1.tables[name]) == table_digest(g2.tables[name])
    assert g1.truth == g2.truth


def test_different_seed_changes_tables() -> None:
    g1, g2 = build_golden(seed=1), build_golden(seed=2)
    assert table_digest(g1.tables["A"]) != table_digest(g2.tables["A"])


def test_round_to_is_half_away_from_zero() -> None:
    s = pd.Series([1_500, 2_500, 499, 500, -1_500], dtype=np.int64)
    assert _round_to(s, 1_000).tolist() == [2_000, 3_000, 0, 1_000, -2_000]


def test_cli_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"]) == 0
    assert "digests" in capsys.readouterr().out
