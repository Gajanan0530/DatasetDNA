"""Contract tests for benchmark/mutations.py (OWNER module). See docs/contracts/mutations.md.

These are skipped until the owner creates the module (`make test-owner` runs them strictly).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from tests.owner import import_owner_module
from tests.tables import CITIES, make_table, rng

pytestmark = pytest.mark.owner_pending
m = import_owner_module("benchmark.mutations")

L = m.Label


# ----------------------------------------------------------------------------- helpers


def check_invariants(parent: pd.DataFrame, res: Any, *, n_parents: int = 1) -> None:
    """Contract invariants 3-7 for any MutationResult."""
    child = res.child
    assert isinstance(child, pd.DataFrame)
    assert isinstance(child.index, pd.RangeIndex)
    assert child.index.start == 0 and child.index.step == 1
    assert child.shape[0] >= 1 and child.shape[1] >= 1

    assert isinstance(res.row_map, np.ndarray) and res.row_map.dtype == np.int64
    assert isinstance(res.row_parent, np.ndarray) and res.row_parent.dtype == np.int64
    assert len(res.row_map) == len(child) == len(res.row_parent)
    assert (res.row_parent >= 0).all() and (res.row_parent < n_parents).all()
    if n_parents == 1:
        assert (res.row_map >= 0).all() and (res.row_map < len(parent)).all()

    assert list(res.col_map.keys()) == list(child.columns)
    for lineage in res.col_map.values():
        assert isinstance(lineage, m.ColumnLineage)
        assert isinstance(lineage.transforms, tuple)
        for t in lineage.transforms:
            assert isinstance(t, m.Transform)

    assert isinstance(res.labels, frozenset) and res.labels
    assert all(isinstance(x, m.Label) for x in res.labels)

    assert isinstance(res.steps, tuple) and res.steps
    for s in res.steps:
        assert isinstance(s, m.Step)
        json.dumps(dict(s.params))  # must be JSON-serializable


def assert_same_result(a: Any, b: Any) -> None:
    pd.testing.assert_frame_equal(a.child, b.child)
    assert a.labels == b.labels
    assert a.steps == b.steps
    np.testing.assert_array_equal(a.row_map, b.row_map)
    np.testing.assert_array_equal(a.row_parent, b.row_parent)
    assert dict(a.col_map) == dict(b.col_map)


def source_rows(parent: pd.DataFrame, res: Any, cols: list[str]) -> pd.DataFrame:
    return cast(pd.DataFrame, parent.iloc[res.row_map][cols].reset_index(drop=True))


def pairs(parent_col: pd.Series, child_col: pd.Series) -> set[tuple[Any, Any]]:
    mask = parent_col.notna().to_numpy() & child_col.notna().to_numpy()
    return set(zip(parent_col[mask].tolist(), child_col[mask].tolist(), strict=True))


def assert_bijection(parent_col: pd.Series, child_col: pd.Series) -> None:
    ps = pairs(parent_col, child_col)
    left = [p for p, _ in ps]
    right = [c for _, c in ps]
    assert len(set(left)) == len(left), "one parent value maps to several child values"
    assert len(set(right)) == len(right), "several parent values map to one child value"


# A representative call for every unary mutation, used by the generic tests.
UNARY_CASES: list[tuple[str, Mapping[str, Any]]] = [
    ("shuffle", {}),
    ("sample_rows", {"frac": 0.3}),
    ("filter_rows", {"column": "age", "keep_frac": 0.5}),
    ("filter_rows", {"column": "city", "keep_frac": 0.5}),
    ("drop_columns", {"columns": ["city", "score"]}),
    ("add_id_column", {}),
    ("round_numeric", {"column": "income", "step": 1000.0}),
    ("scale_numeric", {"column": "income", "factor": 0.001, "offset": 1.0}),
    ("standardize", {"column": "score"}),
    ("bin_numeric", {"column": "age", "n_bins": 4, "strategy": "quantile"}),
    ("recode_categories", {"column": "city"}),
    ("integer_encode", {"column": "city", "order": "random"}),
    ("one_hot", {"column": "city"}),
    ("change_target", {"target": "label", "mode": "relabel"}),
    ("change_target", {"target": "label", "mode": "binarize"}),
    ("change_target", {"target": "label", "mode": "merge"}),
    ("add_gaussian_noise", {"column": "score", "rel_scale": 0.1}),
]
EXPECTED_LABEL = {
    "shuffle": "EXACT_COPY",
    "sample_rows": "ROW_SUBSET",
    "filter_rows": "ROW_SUBSET",
    "drop_columns": "COLUMN_SUBSET",
    "add_id_column": "EXACT_COPY",
    "round_numeric": "NUMERIC_TRANSFORM",
    "scale_numeric": "NUMERIC_TRANSFORM",
    "standardize": "NUMERIC_TRANSFORM",
    "bin_numeric": "NUMERIC_TRANSFORM",
    "recode_categories": "RECODE",
    "integer_encode": "RECODE",
    "one_hot": "RECODE",
    "change_target": "TARGET_CHANGE",
    "add_gaussian_noise": "NOISE",
}
IDS = [f"{n}-{'-'.join(map(str, p.values()))}" for n, p in UNARY_CASES]


def call(fn_name: str, df: pd.DataFrame, seed: int = 0, **params: Any) -> Any:
    fn: Callable[..., Any] = getattr(m, fn_name)
    return fn(df, rng(seed), **params)


# ----------------------------------------------------------------------------- types


def test_label_members_match_taxonomy() -> None:
    names = {
        "EXACT_COPY",
        "ROW_SUBSET",
        "COLUMN_SUBSET",
        "MERGE",
        "RECODE",
        "NUMERIC_TRANSFORM",
        "TARGET_CHANGE",
        "NOISE",
    }
    assert {x.name for x in L} == names
    for x in L:
        assert x.value == x.name
        assert x == x.name  # StrEnum


def test_result_types_are_frozen() -> None:
    res = call("shuffle", make_table(20))
    with pytest.raises(AttributeError):
        res.labels = frozenset()


# ----------------------------------------------------------------------------- generic


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_invariants_and_label(name: str, params: Mapping[str, Any]) -> None:
    df = make_table()
    res = call(name, df, **params)
    check_invariants(df, res)
    assert res.labels == frozenset({L(EXPECTED_LABEL[name])})
    assert len(res.steps) == 1
    assert res.steps[0].name == name


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_input_not_modified(name: str, params: Mapping[str, Any]) -> None:
    df = make_table()
    before = df.copy(deep=True)
    call(name, df, **params)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_deterministic(name: str, params: Mapping[str, Any]) -> None:
    df = make_table()
    assert_same_result(call(name, df, seed=7, **params), call(name, df, seed=7, **params))


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_step_params_are_the_kwargs_and_hold_no_cell_values(
    name: str, params: Mapping[str, Any]
) -> None:
    df = make_table()
    res = call(name, df, **params)
    step_params = dict(res.steps[0].params)
    for k, v in params.items():
        assert step_params[k] == v
    dumped = json.dumps(step_params, ensure_ascii=False)
    for city in CITIES:
        assert city not in dumped, "a cell value leaked into Step.params"


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_untouched_columns_keep_values_and_dtype(name: str, params: Mapping[str, Any]) -> None:
    df = make_table()
    res = call(name, df, **params)
    touched = {params.get("column"), params.get("target")}
    for col in res.child.columns:
        lineage = res.col_map[col]
        if lineage.transforms or lineage.source is None or lineage.source in touched:
            continue
        assert lineage.source == col
        expected = df[col].iloc[res.row_map].reset_index(drop=True)
        pd.testing.assert_series_equal(res.child[col], expected, check_names=False)


@pytest.mark.parametrize(("name", "params"), UNARY_CASES, ids=IDS)
def test_empty_table_rejected(name: str, params: Mapping[str, Any]) -> None:
    df = make_table().iloc[0:0]
    with pytest.raises(ValueError):
        call(name, df, **params)


@pytest.mark.parametrize(
    ("name", "params"),
    [(n, p) for n, p in UNARY_CASES if "column" in p or "target" in p],
    ids=[i for i, (_, p) in zip(IDS, UNARY_CASES, strict=True) if "column" in p or "target" in p],
)
def test_unknown_column_raises_key_error(name: str, params: Mapping[str, Any]) -> None:
    bad = dict(params)
    key = "column" if "column" in bad else "target"
    bad[key] = "no_such_column"
    with pytest.raises(KeyError):
        call(name, make_table(), **bad)


# ----------------------------------------------------------------------------- shuffle


def test_shuffle_is_a_permutation() -> None:
    df = make_table()
    res = call("shuffle", df)
    assert sorted(res.row_map.tolist()) == list(range(len(df)))
    assert set(res.child.columns) == set(df.columns)
    assert not np.array_equal(res.row_map, np.arange(len(df)))
    pd.testing.assert_frame_equal(res.child, source_rows(df, res, list(res.child.columns)))


# ----------------------------------------------------------------------------- row subsets


def test_sample_rows_size_order_and_content() -> None:
    df = make_table()
    res = call("sample_rows", df, frac=0.3)
    assert len(res.child) == 60
    assert (np.diff(res.row_map) > 0).all(), "rows keep their original relative order"
    assert len(set(res.row_map.tolist())) == len(res.row_map)
    pd.testing.assert_frame_equal(res.child, source_rows(df, res, list(df.columns)))


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_sample_rows_bad_frac(frac: float) -> None:
    with pytest.raises(ValueError):
        call("sample_rows", make_table(), frac=frac)


def test_sample_rows_tiny_frac_keeps_one_row() -> None:
    assert len(call("sample_rows", make_table(10), frac=0.01).child) == 1


@pytest.mark.parametrize(
    ("name", "params"),
    [("sample_rows", {"frac": 0.5}), ("filter_rows", {"column": "age", "keep_frac": 0.5})],
)
def test_row_subset_needs_two_rows(name: str, params: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        call(name, make_table(1), **params)


def test_filter_rows_numeric() -> None:
    df = make_table()
    res = call("filter_rows", df, column="age", keep_frac=0.5)
    thr = np.quantile(df["age"].to_numpy(), 0.5, method="lower")
    assert (res.child["age"] <= thr).all()
    assert len(res.child) == int((df["age"] <= thr).sum())
    pd.testing.assert_frame_equal(res.child, source_rows(df, res, list(df.columns)))


def test_filter_rows_numeric_drops_missing() -> None:
    df = make_table()
    res = call("filter_rows", df, column="income", keep_frac=0.9)
    assert res.child["income"].notna().all()


def test_filter_rows_categorical() -> None:
    df = make_table()
    res = call("filter_rows", df, column="city", keep_frac=0.5)
    kept = set(res.child["city"].tolist())
    assert res.child["city"].notna().all()
    assert len(kept) == 2  # floor(0.5 * 5)
    assert len(res.child) == int(df["city"].isin(kept).sum())


def test_filter_rows_ties_at_threshold() -> None:
    df = pd.DataFrame({"x": [1, 1, 1, 1, 2], "y": list("abcde")})
    res = call("filter_rows", df, column="x", keep_frac=0.5)
    assert len(res.child) == 4


def test_filter_rows_not_a_proper_subset_raises() -> None:
    df = pd.DataFrame({"x": [3, 3, 3, 3], "y": list("abcd")})
    with pytest.raises(ValueError):
        call("filter_rows", df, column="x", keep_frac=0.5)


def test_filter_rows_single_category_raises() -> None:
    df = pd.DataFrame({"c": pd.Series(["a"] * 5, dtype="string"), "y": range(5)})
    with pytest.raises(ValueError):
        call("filter_rows", df, column="c", keep_frac=0.5)


def test_split_rows_partition() -> None:
    df = make_table()
    train, test = m.split_rows(df, rng(), test_frac=0.25)
    check_invariants(df, train)
    check_invariants(df, test)
    assert len(test.child) == 50 and len(train.child) == 150
    both = np.concatenate([train.row_map, test.row_map])
    assert sorted(both.tolist()) == list(range(len(df)))
    assert train.labels == test.labels == frozenset({L.ROW_SUBSET})
    for part in (train, test):
        pd.testing.assert_frame_equal(part.child, source_rows(df, part, list(df.columns)))


@pytest.mark.parametrize("test_frac", [0.0, 1.0, -0.2])
def test_split_rows_bad_frac(test_frac: float) -> None:
    with pytest.raises(ValueError):
        m.split_rows(make_table(10), rng(), test_frac=test_frac)


def test_split_rows_needs_two_rows() -> None:
    with pytest.raises(ValueError):
        m.split_rows(make_table(1), rng(), test_frac=0.5)


# ----------------------------------------------------------------------------- columns


def test_drop_columns() -> None:
    df = make_table()
    res = call("drop_columns", df, columns=["city"])
    assert "city" not in res.child.columns
    assert set(res.child.columns) == set(df.columns) - {"city"}
    pd.testing.assert_frame_equal(res.child, source_rows(df, res, list(res.child.columns)))


@pytest.mark.parametrize("cols", [[], ["age", "income", "city", "score", "label"]])
def test_drop_columns_must_be_proper(cols: list[str]) -> None:
    with pytest.raises(ValueError):
        call("drop_columns", make_table(), columns=cols)


def test_drop_columns_unknown() -> None:
    with pytest.raises(KeyError):
        call("drop_columns", make_table(), columns=["nope"])


def test_add_id_column() -> None:
    df = make_table()
    res = call("add_id_column", df)
    assert res.child["row_id"].dtype == np.int64
    assert res.child["row_id"].is_unique
    lineage = res.col_map["row_id"]
    assert lineage.source is None
    assert [t.kind for t in lineage.transforms] == ["new"]


def test_add_id_column_name_clash() -> None:
    with pytest.raises(ValueError):
        call("add_id_column", make_table(), name="age")


# ----------------------------------------------------------------------------- numeric


def test_round_numeric_int_keeps_dtype() -> None:
    df = make_table()
    res = call("round_numeric", df, column="age", step=10.0)
    assert res.child["age"].dtype == np.int64
    assert (res.child["age"] % 10 == 0).all()
    assert (res.child["age"] - df["age"].iloc[res.row_map].to_numpy()).abs().max() <= 5
    assert [t.kind for t in res.col_map["age"].transforms] == ["round"]


def test_round_numeric_float_and_nan() -> None:
    df = make_table()
    res = call("round_numeric", df, column="income", step=1000.0)
    assert res.child["income"].dtype == np.float64
    pd.testing.assert_series_equal(
        res.child["income"].isna(), df["income"].isna(), check_names=False
    )
    vals = res.child["income"].dropna()
    assert np.allclose(vals % 1000, 0)


def test_round_numeric_half_away_from_zero() -> None:
    df = pd.DataFrame({"x": [-15.0, -5.0, 5.0, 15.0, 25.0], "y": range(5)})
    res = call("round_numeric", df, column="x", step=10.0)
    assert res.child["x"].tolist() == [-20.0, -10.0, 10.0, 20.0, 30.0]


def test_round_numeric_extreme_magnitudes() -> None:
    df = pd.DataFrame({"big": [1e12 + 0.4, 3e15], "small": [0.000123, 0.000149], "z": [1, 2]})
    assert call("round_numeric", df, column="big", step=1.0).child["big"].tolist() == [1e12, 3e15]
    small = call("round_numeric", df, column="small", step=1e-4).child["small"].to_numpy()
    assert np.allclose(small, [0.0001, 0.0001])


@pytest.mark.parametrize("step", [0.0, -1.0])
def test_round_numeric_bad_step(step: float) -> None:
    with pytest.raises(ValueError):
        call("round_numeric", make_table(), column="age", step=step)


@pytest.mark.parametrize(
    "name", ["round_numeric", "scale_numeric", "standardize", "bin_numeric", "add_gaussian_noise"]
)
def test_numeric_mutations_reject_strings(name: str) -> None:
    table: dict[str, dict[str, Any]] = {
        "round_numeric": {"step": 1.0},
        "scale_numeric": {"factor": 2.0},
        "standardize": {},
        "bin_numeric": {"n_bins": 3, "strategy": "uniform"},
        "add_gaussian_noise": {"rel_scale": 0.1},
    }
    params = table[name]
    with pytest.raises(TypeError):
        call(name, make_table(), column="city", **params)


def test_scale_numeric() -> None:
    df = make_table()
    res = call("scale_numeric", df, column="income", factor=0.001, offset=1.0)
    assert res.child["income"].dtype == np.float64
    expected = df["income"] * 0.001 + 1.0
    pd.testing.assert_series_equal(res.child["income"], expected, check_names=False)


def test_scale_numeric_zero_factor() -> None:
    with pytest.raises(ValueError):
        call("scale_numeric", make_table(), column="income", factor=0.0)


def test_standardize() -> None:
    df = make_table()
    res = call("standardize", df, column="income")
    out = res.child["income"]
    assert out.dtype == np.float64
    assert out.isna().equals(df["income"].isna())
    assert abs(out.mean()) < 1e-9
    assert abs(out.std(ddof=0) - 1.0) < 1e-9


def test_standardize_constant_raises() -> None:
    df = pd.DataFrame({"x": [2.0] * 5, "y": range(5)})
    with pytest.raises(ValueError):
        call("standardize", df, column="x")


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_bin_numeric(strategy: str) -> None:
    df = make_table()
    res = call("bin_numeric", df, column="income", n_bins=4, strategy=strategy)
    out = res.child["income"]
    assert str(out.dtype) == "Int64"
    assert out.isna().equals(df["income"].isna())
    codes = out.dropna().astype(int)
    assert codes.min() >= 0 and codes.max() <= 3
    order = df["income"].dropna().sort_values().index
    assert (np.diff(out.loc[order].astype(int).to_numpy()) >= 0).all(), "bins must be monotone"


def test_bin_numeric_bad_bins() -> None:
    with pytest.raises(ValueError):
        call("bin_numeric", make_table(), column="age", n_bins=1, strategy="uniform")


def test_add_gaussian_noise() -> None:
    df = make_table()
    res = call("add_gaussian_noise", df, column="score", rel_scale=0.1)
    out = res.child["score"]
    assert out.dtype == np.float64
    diff = out - df["score"]
    assert (diff != 0).all()
    sd = df["score"].std(ddof=0)
    assert 0.07 * sd < diff.std(ddof=0) < 0.13 * sd


def test_add_gaussian_noise_preserves_nan() -> None:
    df = make_table()
    res = call("add_gaussian_noise", df, column="income", rel_scale=0.1)
    assert res.child["income"].isna().equals(df["income"].isna())


@pytest.mark.parametrize("rel_scale", [0.0, -0.5])
def test_add_gaussian_noise_bad_scale(rel_scale: float) -> None:
    with pytest.raises(ValueError):
        call("add_gaussian_noise", make_table(), column="score", rel_scale=rel_scale)


def test_add_gaussian_noise_constant_raises() -> None:
    df = pd.DataFrame({"x": [2.0] * 5, "y": range(5)})
    with pytest.raises(ValueError):
        call("add_gaussian_noise", df, column="x", rel_scale=0.1)


# ----------------------------------------------------------------------------- recode


def test_recode_categories_bijection() -> None:
    df = make_table()
    res = call("recode_categories", df, column="city")
    out = res.child["city"]
    assert str(out.dtype) == "string"
    assert out.isna().equals(df["city"].isna())
    assert out.nunique() == df["city"].nunique()
    assert set(out.dropna()).isdisjoint(CITIES), "categories must actually be renamed"
    assert_bijection(df["city"], out)


def test_recode_rejects_float_column() -> None:
    with pytest.raises(TypeError):
        call("recode_categories", make_table(), column="score")


@pytest.mark.parametrize("order", ["sorted", "random"])
def test_integer_encode(order: str) -> None:
    df = make_table()
    res = call("integer_encode", df, column="city", order=order)
    out = res.child["city"]
    assert str(out.dtype) == "Int64"
    assert out.isna().equals(df["city"].isna())
    assert sorted(out.dropna().unique().tolist()) == list(range(df["city"].nunique()))
    assert_bijection(df["city"], out)
    if order == "sorted":
        mapping = dict(pairs(df["city"], out))
        cats = sorted(mapping)
        assert [mapping[c] for c in cats] == list(range(len(cats)))


def test_one_hot() -> None:
    df = make_table()
    res = call("one_hot", df, column="city")
    k = df["city"].nunique()
    new = [f"city__{j}" for j in range(k)]
    assert "city" not in res.child.columns
    assert list(res.child.columns[-k:]) == new
    block = res.child[new]
    assert all(block[c].dtype == np.int64 for c in new)
    row_sums = block.sum(axis=1)
    assert (row_sums[df["city"].notna().to_numpy()] == 1).all()
    assert (row_sums[df["city"].isna().to_numpy()] == 0).all()
    for c in new:
        assert res.col_map[c].source == "city"
        assert [t.kind for t in res.col_map[c].transforms] == ["one_hot"]
        # each new column corresponds to exactly one category
        assert df["city"][block[c].to_numpy() == 1].nunique() == 1


def test_one_hot_name_clash() -> None:
    df = make_table()
    df["city__0"] = 1
    with pytest.raises(ValueError):
        call("one_hot", df, column="city")


# ----------------------------------------------------------------------------- target


def test_change_target_relabel() -> None:
    df = make_table()
    res = call("change_target", df, target="label", mode="relabel")
    out = res.child["label"]
    assert str(out.dtype) == "string"
    assert out.nunique() == df["label"].nunique()
    assert_bijection(df["label"], out)


def test_change_target_binarize() -> None:
    df = make_table()
    res = call("change_target", df, target="label", mode="binarize")
    out = res.child["label"]
    assert out.dtype == np.int64
    assert set(out.unique()) == {0, 1}
    positives = set(df["label"][out.to_numpy() == 1].unique())
    assert len(positives) == 1
    assert (out.to_numpy() == df["label"].isin(positives).to_numpy().astype(int)).all()


def test_change_target_merge() -> None:
    df = make_table()
    res = call("change_target", df, target="label", mode="merge")
    out = res.child["label"]
    assert out.dtype == df["label"].dtype
    assert out.nunique() == df["label"].nunique() - 1
    changed = df["label"] != out
    assert changed.any()
    assert df["label"][changed].nunique() == 1  # exactly one class was folded into another


def test_change_target_missing_values_rejected() -> None:
    df = make_table()
    with pytest.raises(ValueError):
        call("change_target", df, target="city", mode="relabel")


@pytest.mark.parametrize(("mode", "n_classes"), [("merge", 2), ("binarize", 1), ("relabel", 1)])
def test_change_target_too_few_classes(mode: str, n_classes: int) -> None:
    df = pd.DataFrame({"y": [i % n_classes for i in range(10)], "x": range(10)})
    with pytest.raises(ValueError):
        call("change_target", df, target="y", mode=mode)


# ----------------------------------------------------------------------------- merge


def test_concat_rows() -> None:
    a = make_table(30, seed=1)
    b = make_table(20, seed=2)[["label", "score", "city", "income", "age"]]
    res = m.concat_rows([a, b], rng())
    check_invariants(a, res, n_parents=2)
    assert res.labels == frozenset({L.MERGE})
    assert len(res.child) == 50
    assert list(res.child.columns) == list(a.columns)
    seen = set(zip(res.row_parent.tolist(), res.row_map.tolist(), strict=True))
    assert seen == {(0, i) for i in range(30)} | {(1, i) for i in range(20)}
    parents = [a, b]
    for i in range(len(res.child)):
        src = parents[res.row_parent[i]].iloc[res.row_map[i]][list(a.columns)]
        pd.testing.assert_series_equal(res.child.iloc[i], src, check_names=False, check_dtype=False)


def test_concat_rows_needs_two_parents() -> None:
    with pytest.raises(ValueError):
        m.concat_rows([make_table(10)], rng())


def test_concat_rows_column_mismatch() -> None:
    a = make_table(10)
    with pytest.raises(ValueError):
        m.concat_rows([a, a.drop(columns=["city"])], rng())


# ----------------------------------------------------------------------------- compose


def test_compose_golden_like_chain() -> None:
    df = make_table()
    res = m.compose(
        df,
        rng(),
        [
            (m.sample_rows, {"frac": 0.6}),
            (m.round_numeric, {"column": "income", "step": 1000.0}),
            (m.drop_columns, {"columns": ["city"]}),
            (m.add_id_column, {}),
            (m.shuffle, {}),
        ],
    )
    check_invariants(df, res)
    assert res.labels == frozenset({L.ROW_SUBSET, L.COLUMN_SUBSET, L.NUMERIC_TRANSFORM})
    assert [s.name for s in res.steps] == [
        "sample_rows",
        "round_numeric",
        "drop_columns",
        "add_id_column",
        "shuffle",
    ]
    assert len(res.child) == 120
    # untouched columns trace back to the ORIGINAL table through the chained row_map
    for col in ["age", "score", "label"]:
        expected = df[col].iloc[res.row_map].reset_index(drop=True)
        pd.testing.assert_series_equal(res.child[col], expected, check_names=False)
    assert res.col_map["income"].source == "income"
    assert [t.kind for t in res.col_map["income"].transforms] == ["round"]
    assert res.col_map["row_id"].source is None


def test_compose_drops_exact_copy_when_other_labels() -> None:
    df = make_table()
    res = m.compose(df, rng(), [(m.shuffle, {}), (m.sample_rows, {"frac": 0.5})])
    assert res.labels == frozenset({L.ROW_SUBSET})


def test_compose_only_copies_is_exact_copy() -> None:
    df = make_table()
    res = m.compose(df, rng(), [(m.shuffle, {}), (m.add_id_column, {})])
    assert res.labels == frozenset({L.EXACT_COPY})


def test_compose_chains_column_lineage() -> None:
    df = make_table()
    res = m.compose(
        df, rng(), [(m.recode_categories, {"column": "city"}), (m.one_hot, {"column": "city"})]
    )
    for col in [c for c in res.child.columns if c.startswith("city__")]:
        assert res.col_map[col].source == "city"
        assert [t.kind for t in res.col_map[col].transforms] == ["recode", "one_hot"]


def test_compose_is_deterministic() -> None:
    df = make_table()
    steps = [
        (m.sample_rows, {"frac": 0.5}),
        (m.add_gaussian_noise, {"column": "score", "rel_scale": 0.2}),
    ]
    assert_same_result(m.compose(df, rng(3), steps), m.compose(df, rng(3), steps))


def test_compose_empty_steps() -> None:
    with pytest.raises(ValueError):
        m.compose(make_table(), rng(), [])


# ----------------------------------------------------------------------------- unicode


def test_unicode_column_names() -> None:
    df = make_table().rename(columns={"city": "ville_é", "income": "收入"})
    res = call("round_numeric", df, column="收入", step=100.0)
    check_invariants(df, res)
    res2 = call("recode_categories", df, column="ville_é")
    check_invariants(df, res2)


# ----------------------------------------------------------------------------- contract v1.2


def test_change_target_relabel_uses_new_names() -> None:
    df = pd.DataFrame({"y": [0, 1] * 10, "x": range(20)})
    for seed in range(20):
        out = call("change_target", df, seed=seed, target="y", mode="relabel").child["y"]
        old = {str(v) for v in df["y"].unique()} | set(df["y"].unique().tolist())
        assert set(out.unique().tolist()).isdisjoint(old), f"seed {seed}: kept an old class name"


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_bin_numeric_constant_column_raises(strategy: str) -> None:
    df = pd.DataFrame({"x": [5.0] * 6, "y": range(6)})
    with pytest.raises(ValueError):
        call("bin_numeric", df, column="x", n_bins=3, strategy=strategy)


NUMERIC_VALUE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("filter_rows", {"keep_frac": 0.5}),
    ("round_numeric", {"step": 1.0}),
    ("scale_numeric", {"factor": 2.0}),
    ("standardize", {}),
    ("bin_numeric", {"n_bins": 3, "strategy": "uniform"}),
    ("add_gaussian_noise", {"rel_scale": 0.1}),
]
CATEGORY_VALUE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("filter_rows", {"keep_frac": 0.5}),
    ("recode_categories", {}),
    ("integer_encode", {"order": "sorted"}),
    ("one_hot", {}),
]


@pytest.mark.parametrize(("fn_name", "params"), NUMERIC_VALUE_CASES)
def test_all_missing_numeric_column_raises(fn_name: str, params: dict[str, Any]) -> None:
    df = pd.DataFrame({"x": [np.nan] * 4, "y": range(4)})
    with pytest.raises(ValueError):
        call(fn_name, df, column="x", **params)


@pytest.mark.parametrize(("fn_name", "params"), CATEGORY_VALUE_CASES)
def test_all_missing_category_column_raises(fn_name: str, params: dict[str, Any]) -> None:
    df = pd.DataFrame({"c": pd.Series([pd.NA] * 4, dtype="string"), "y": range(4)})
    with pytest.raises(ValueError):
        call(fn_name, df, column="c", **params)


def test_round_numeric_decimal_steps_are_clean() -> None:
    df = pd.DataFrame({"x": [0.3, 1.1, 2.7, 0.06, 12.34], "y": range(5)})
    out = call("round_numeric", df, column="x", step=0.1).child["x"].tolist()
    assert out == [0.3, 1.1, 2.7, 0.1, 12.3]
    out2 = call("round_numeric", df, column="x", step=0.01).child["x"].tolist()
    assert out2 == [0.3, 1.1, 2.7, 0.06, 12.34]


def test_round_numeric_nullable_int_keeps_dtype() -> None:
    df = pd.DataFrame({"x": pd.array([11, 26, None, 44], dtype="Int64"), "y": range(4)})
    out = call("round_numeric", df, column="x", step=10.0).child["x"]
    assert str(out.dtype) == "Int64"
    assert out.isna().tolist() == [False, False, True, False]
    assert out.dropna().tolist() == [10, 30, 40]


@pytest.mark.parametrize(
    ("fn_name", "params"),
    [
        ("recode_categories", {}),
        ("integer_encode", {"order": "sorted"}),
        ("one_hot", {}),
    ],
)
def test_category_mutations_accept_integer_columns(fn_name: str, params: dict[str, Any]) -> None:
    df = make_table()
    res = call(fn_name, df, column="label", **params)
    check_invariants(df, res)
    assert res.labels == frozenset({L.RECODE})


# ----------------------------------------------------------------------------- contract v1.3


@pytest.mark.parametrize(
    ("dtype", "values", "expected", "expected_dtype"),
    [
        ("int8", [120, 125, 3], [120, 130, 0], "int64"),  # 130 does not fit int8: widen
        ("int8", [12, 3, -14], [10, 0, -10], "int8"),  # fits: keep dtype
        ("uint8", [120, 125, 3], [120, 130, 0], "uint8"),  # 130 fits uint8: keep dtype
        ("uint8", [255, 3, 7], [260, 0, 10], "int64"),  # 260 does not fit uint8: widen
        ("int16", [32765, 5, 1], [32770, 10, 0], "int64"),
    ],
)
def test_round_numeric_small_int_widens_only_when_needed(
    dtype: str, values: list[int], expected: list[int], expected_dtype: str
) -> None:
    df = pd.DataFrame({"x": pd.Series(values, dtype=dtype), "y": range(3)})
    out = call("round_numeric", df, column="x", step=10.0).child["x"]
    assert str(out.dtype) == expected_dtype
    assert out.tolist() == expected


def test_round_numeric_nullable_small_int_widens_to_nullable() -> None:
    df = pd.DataFrame({"x": pd.array([120, None, 125], dtype="Int8"), "y": range(3)})
    out = call("round_numeric", df, column="x", step=10.0).child["x"]
    assert str(out.dtype) == "Int64"
    assert out.isna().tolist() == [False, True, False]
    assert out.dropna().tolist() == [120, 130]
