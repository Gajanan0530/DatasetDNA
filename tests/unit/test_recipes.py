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
    table_digest,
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


def test_v1_false_friend_method_is_the_default_and_unchanged() -> None:
    # v1 manifests carry no method field; they must keep replaying with the v1 method.
    ref = TableRef.model_validate({"base_id": "openml:1", "root_seed": 0, "false_friend": True})
    assert ref.false_friend_method == "normal-v1"
    a = materialize(ref, load)
    b = synthesize_like(BASE, np.random.default_rng(0), "normal-v1")
    pd.testing.assert_frame_equal(a, b)


def test_quantile_false_friend_matches_marginals_not_rows() -> None:
    rng0 = np.random.default_rng(3)
    src = pd.DataFrame(
        {
            "f32": pd.Series(rng0.uniform(0, 1, 5000).round(3), dtype="float32"),
            "skew": rng0.lognormal(0, 1, 5000).round(2),
            "code": rng0.choice([1, 2, 3], 5000).astype(np.int64),
            "count": rng0.poisson(200, 5000).astype(np.int64),
            "nullable": pd.array(rng0.integers(0, 1000, 5000), dtype="Int64"),
            "city": pd.Series(rng0.choice(["a", "b", "c"], 5000), dtype="string"),
        }
    )
    src.loc[:499, "skew"] = np.nan
    src.loc[:99, "nullable"] = pd.NA
    ff = synthesize_like(src, np.random.default_rng(0), "quantile-v2")
    assert list(ff.dtypes) == list(src.dtypes)
    # precision kept: float32 values with 3 decimals stay on a 3-decimal grid
    assert ff["f32"].nunique() <= 1001
    # shape kept: quantiles close to the source
    for col in ("skew", "count"):
        q_src = src[col].quantile([0.1, 0.5, 0.9]).to_numpy()
        q_ff = ff[col].quantile([0.1, 0.5, 0.9]).to_numpy()
        assert np.allclose(q_ff, q_src, rtol=0.1), col
    assert abs(ff["skew"].isna().mean() - 0.1) < 0.02
    assert abs(ff["nullable"].isna().mean() - 0.02) < 0.01
    assert set(ff["code"]) <= {1, 2, 3} and set(ff["city"].dropna()) <= {"a", "b", "c"}
    # rows are independent: almost no full source row is reproduced
    assert len(ff.merge(src, how="inner")) <= 5
    pd.testing.assert_frame_equal(ff, synthesize_like(src, np.random.default_rng(0), "quantile-v2"))


def test_table_digest_detects_changes() -> None:
    d = table_digest(BASE)
    assert d == table_digest(BASE.copy())
    changed = BASE.copy()
    changed["score"] = changed["score"] + np.where(changed.index == 0, 1e-9, 0.0)
    assert table_digest(changed) != d
    assert table_digest(BASE.rename(columns={"age": "Age"})) != d
    assert table_digest(BASE.astype({"age": "float64"})) != d


def test_v1_manifest_still_loads_and_verifies() -> None:
    from benchmark.manifest import MANIFEST_ROOT, load_split, verify_manifest

    v1 = MANIFEST_ROOT / "v1"
    verify_manifest(v1)
    ffs = [p for p in load_split(v1, "val") if p.kind == "false_friend"]
    assert ffs and all(p.b.false_friend_method == "normal-v1" for p in ffs)
