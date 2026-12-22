"""Unit tests for datasetdna/models/relation.py (OWNER).

See docs/contracts/relation.md.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from tests.owner import import_owner_module
from tests.pair_feature_helpers import aligned, named, tbl
from tests.relation_helpers import COL, NAMES, WIDTH, synthetic

pytestmark = pytest.mark.owner_pending
rm = import_owner_module("datasetdna.models.relation")
pf = import_owner_module("datasetdna.features.pair_features")


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, list[str], list[frozenset[str]]]:
    return synthetic()


@pytest.fixture(scope="module")
def model(data: Any) -> Any:
    x, edge, labels = data
    return rm.RelationModel(seed=7).fit(x, edge, labels)


# --------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert tuple(rm.EDGE_TYPES) == ("PARENT_OF", "SIBLING", "UNRELATED")
    assert tuple(rm.LABELS) == (
        "EXACT_COPY",
        "ROW_SUBSET",
        "COLUMN_SUBSET",
        "MERGE",
        "RECODE",
        "NUMERIC_TRANSFORM",
        "TARGET_CHANGE",
        "NOISE",
    )
    p = dict(rm.XGB_PARAMS)
    assert p["n_estimators"] == 300
    assert p["max_depth"] == 4
    assert p["learning_rate"] == 0.05
    assert p["subsample"] == 0.8
    assert p["colsample_bytree"] == 0.8
    assert p["tree_method"] == "hist"
    assert p["n_jobs"] == 1
    assert "random_state" not in p


# --------------------------------------------------------------------------- swap_features


def test_swap_features_swaps_blocks_and_negates_diffs() -> None:
    x = np.arange(2 * WIDTH, dtype=float).reshape(2, WIDTH)
    x[1, COL["diff_row_ratio"]] = np.nan
    before = x.copy()
    s = rm.swap_features(x)
    np.testing.assert_array_equal(x, before)  # input untouched
    assert s is not x and s.shape == x.shape
    for name, j in COL.items():
        if name.startswith("ab_"):
            np.testing.assert_array_equal(s[:, j], x[:, COL["ba_" + name[3:]]])
        elif name.startswith("ba_"):
            np.testing.assert_array_equal(s[:, j], x[:, COL["ab_" + name[3:]]])
        elif name.startswith("diff_"):
            np.testing.assert_array_equal(s[:, j], -x[:, j])
        else:
            np.testing.assert_array_equal(s[:, j], x[:, j])
    assert np.isnan(s[1, COL["diff_row_ratio"]])


def test_swap_features_matches_pair_features_of_swapped_tables() -> None:
    a = tbl(named("x", range(1, 101)), named("y", range(300, 340)), n_rows=1000)
    b = tbl(named("x", range(1, 61)), named("z", range(900, 950)), n_rows=400)
    ab, ba = aligned(a, b)
    row_ab = np.array([list(pf.pair_features(a, b, ab, ba).values())])
    row_ba = np.array([list(pf.pair_features(b, a, ba, ab).values())])
    np.testing.assert_array_equal(rm.swap_features(row_ab), row_ba)


@pytest.mark.parametrize(
    "bad", [np.zeros(WIDTH), np.zeros((2, WIDTH - 1)), np.zeros((1, 1, WIDTH))]
)
def test_swap_features_rejects_wrong_shapes(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rm.swap_features(bad)


def test_swap_features_allows_empty() -> None:
    assert rm.swap_features(np.zeros((0, WIDTH))).shape == (0, WIDTH)


# --------------------------------------------------------------------------- fit and predict


def test_output_shapes_ranges_and_sums(model: Any, data: Any) -> None:
    x, _, _ = data
    out = model.predict(x)
    n = x.shape[0]
    assert out.p_edge.shape == (n, 3)
    assert out.p_related.shape == (n,)
    assert out.p_labels.shape == (n, 8)
    for arr in (out.p_edge, out.p_related, out.p_labels):
        assert np.all(arr >= 0.0) and np.all(arr <= 1.0)
    np.testing.assert_allclose(out.p_edge.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(out.p_related, 1.0 - out.p_edge[:, 2])


def test_feature_names_stored(model: Any) -> None:
    assert tuple(model.feature_names) == NAMES


def test_fit_returns_self_and_leaves_input_alone(data: Any) -> None:
    x, edge, labels = data
    before = x.copy()
    m = rm.RelationModel(seed=1)
    assert m.fit(x, edge, labels) is m
    np.testing.assert_array_equal(x, before)


def test_learns_separable_edges(model: Any, data: Any) -> None:
    x, edge, _ = data
    out = model.predict(x)
    predicted = [rm.EDGE_TYPES[j] for j in out.p_edge.argmax(axis=1)]
    accuracy = np.mean([p == t for p, t in zip(predicted, edge, strict=True)])
    assert accuracy >= 0.95


def test_learns_labels_on_parent_rows(model: Any, data: Any) -> None:
    x, edge, labels = data
    parent = [i for i, e in enumerate(edge) if e == "PARENT_OF"]
    out = model.predict(x[parent])
    j = rm.LABELS.index("NUMERIC_TRANSFORM")
    truth = np.array(["NUMERIC_TRANSFORM" in labels[i] for i in parent])
    assert np.mean((out.p_labels[:, j] > 0.5) == truth) >= 0.95


def test_order_free(model: Any, data: Any) -> None:
    x, _, _ = data
    a = model.predict(x)
    b = model.predict(rm.swap_features(x))
    np.testing.assert_array_equal(a.p_edge, b.p_edge)
    np.testing.assert_array_equal(a.p_related, b.p_related)
    np.testing.assert_array_equal(a.p_labels, b.p_labels)


def test_label_models_see_only_parent_rows(data: Any) -> None:
    x, edge, labels = data
    m1 = rm.RelationModel(seed=3).fit(x, edge, labels)
    # Add strange non-parent rows: label predictions must not move.
    rng = np.random.default_rng(9)
    extra = rng.normal(5.0, 3.0, size=(30, WIDTH))
    x2 = np.vstack([x, extra])
    edge2 = [*edge, *(["SIBLING", "UNRELATED"] * 15)]
    labels2 = [*labels, *([frozenset()] * 30)]
    m2 = rm.RelationModel(seed=3).fit(x2, edge2, labels2)
    np.testing.assert_array_equal(m1.predict(x).p_labels, m2.predict(x).p_labels)


def test_constant_labels_when_one_class_only(model: Any, data: Any) -> None:
    x, edge, labels = data
    out = model.predict(x)
    # No PARENT_OF row has EXACT_COPY in the synthetic data: constant 0.0.
    np.testing.assert_array_equal(out.p_labels[:, rm.LABELS.index("EXACT_COPY")], 0.0)
    # Every PARENT_OF row has MERGE: constant 1.0.
    all_merge = [
        lab | {"MERGE"} if e == "PARENT_OF" else lab for lab, e in zip(labels, edge, strict=True)
    ]
    m = rm.RelationModel(seed=7).fit(x, edge, all_merge)
    np.testing.assert_array_equal(m.predict(x).p_labels[:, rm.LABELS.index("MERGE")], 1.0)


def test_nan_features_are_accepted(model: Any, data: Any) -> None:
    x, edge, labels = data
    xn = x.copy()
    xn[::3, COL["ab_row_containment"]] = np.nan
    out = rm.RelationModel(seed=7).fit(xn, edge, labels).predict(xn)
    assert np.all(np.isfinite(out.p_edge))


def test_repeatable_and_picklable(model: Any, data: Any) -> None:
    x, edge, labels = data
    again = rm.RelationModel(seed=7).fit(x, edge, labels)
    np.testing.assert_array_equal(model.predict(x).p_edge, again.predict(x).p_edge)
    np.testing.assert_array_equal(model.predict(x).p_labels, again.predict(x).p_labels)
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(model.predict(x).p_edge, clone.predict(x).p_edge)


def test_seed_reaches_xgboost(model: Any, data: Any) -> None:
    # Row and column subsampling depend on the seed, so another seed gives another model.
    x, edge, labels = data
    other = rm.RelationModel(seed=8).fit(x, edge, labels)
    assert not np.array_equal(model.predict(x).p_edge, other.predict(x).p_edge)


def test_predict_empty(model: Any) -> None:
    out = model.predict(np.zeros((0, WIDTH)))
    assert out.p_edge.shape == (0, 3)
    assert out.p_related.shape == (0,)
    assert out.p_labels.shape == (0, 8)


# --------------------------------------------------------------------------- errors


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        rm.RelationModel().predict(np.zeros((1, WIDTH)))


def test_predict_wrong_width_raises(model: Any) -> None:
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, WIDTH + 1)))


def _bad_fits(data: Any) -> list[tuple[str, Any, Any, Any]]:
    x, edge, labels = data
    no_sibling = [e if e != "SIBLING" else "UNRELATED" for e in edge]
    sib_with_label = list(labels)
    sib_with_label[edge.index("SIBLING")] = frozenset({"ROW_SUBSET"})
    return [
        ("wrong width", x[:, :-1], edge, labels),
        ("empty", x[:0], [], []),
        ("edge length", x, edge[:-1], labels),
        ("labels length", x, edge, labels[:-1]),
        ("unknown edge", x, ["COUSIN", *edge[1:]], labels),
        ("unknown label", x, edge, [frozenset({"FOO"}), *labels[1:]]),
        ("labels on non-parent", x, edge, sib_with_label),
        ("missing edge type", x, no_sibling, labels),
        ("1-D", x[0], edge[:1], labels[:1]),
    ]


@pytest.mark.parametrize("case", range(9))
def test_fit_rejects_bad_input(case: int, data: Any) -> None:
    _name, x, edge, labels = _bad_fits(data)[case]
    with pytest.raises(ValueError):
        rm.RelationModel().fit(x, edge, labels)
