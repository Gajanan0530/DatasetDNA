"""Tests for benchmark/recipes.py: recipes replay to the exact same table, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.recipes import (
    SplitPart,
    StepSpec,
    TableRef,
    materialize,
    stable_int,
    synthesize_like,
)
from tests.tables import make_table

BASE = make_table(300, seed=7)


def load(base_id: str) -> pd.DataFrame:
    assert base_id == "openml:1"
    return BASE.copy()


def test_stable_int_is_deterministic_and_distinct() -> None:
    assert stable_int("a", 1) == stable_int("a", 1)
    assert stable_int("a", 1) != stable_int("a", 2)
    assert 0 <= stable_int("x") < 2**63


def test_materialize_is_reproducible() -> None:
    ref = TableRef(
        base_id="openml:1",
        root_seed=1,
        steps=[
            StepSpec(name="sample_rows", params={"frac": 0.5}),
            StepSpec(name="drop_columns", params={"columns": ["score"]}),
        ],
        seed=42,
    )
    a, b = materialize(ref, load), materialize(ref, load)
    pd.testing.assert_frame_equal(a, b)
    assert "score" not in a.columns
    assert len(a) == 150


def test_no_steps_returns_base() -> None:
    ref = TableRef(base_id="openml:1", root_seed=0)
    pd.testing.assert_frame_equal(materialize(ref, load), BASE)


def test_split_parts_are_disjoint_and_merge_rebuilds_all_rows() -> None:
    parts = [
        TableRef(
            base_id="openml:1",
            root_seed=0,
            split=SplitPart(test_frac=0.4, part=p, seed=5),
        )
        for p in ("train", "test")
    ]
    train, test = (materialize(p, load) for p in parts)
    assert len(train) + len(test) == len(BASE)
    merged = materialize(TableRef(base_id="openml:1", root_seed=0, merge_of=parts, seed=3), load)
    assert len(merged) == len(BASE)
    assert sorted(merged["age"].tolist()) == sorted(BASE["age"].tolist())


def test_key_changes_with_recipe() -> None:
    a = TableRef(base_id="openml:1", root_seed=0)
    assert a.key() == TableRef(base_id="openml:1", root_seed=0).key()
    assert a.key() != TableRef(base_id="openml:1", root_seed=1).key()


def test_false_friend_keeps_schema_not_rows() -> None:
    ff = synthesize_like(BASE, np.random.default_rng(0))
    assert list(ff.columns) == list(BASE.columns)
    assert len(ff) == len(BASE)
    assert ff["age"].dtype == BASE["age"].dtype
    assert ff["income"].isna().any()
    assert set(ff["city"].dropna()) <= set(BASE["city"].dropna())
    # rows are independent draws: almost no full source row is reproduced
    common = ff.merge(BASE, how="inner")
    assert len(common) <= 2
    pd.testing.assert_frame_equal(ff, synthesize_like(BASE, np.random.default_rng(0)))


def test_false_friend_via_recipe() -> None:
    ref = TableRef(base_id="openml:1", root_seed=0, false_friend=True, seed=9)
    pd.testing.assert_frame_equal(materialize(ref, load), materialize(ref, load))
