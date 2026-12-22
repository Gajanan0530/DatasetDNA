"""Unit tests for datasetdna/models/direction.py (OWNER).

See docs/contracts/direction.md.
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
dm = import_owner_module("datasetdna.models.direction")
rm = import_owner_module("datasetdna.models.relation")
pf = import_owner_module("datasetdna.features.pair_features")


@pytest.fixture(scope="module")
def parents() -> np.ndarray:
    x, edge, _ = synthetic(n_per_edge=60, seed=2)
    return x[[i for i, e in enumerate(edge) if e == "PARENT_OF"]]


@pytest.fixture(scope="module")
def model(parents: np.ndarray) -> Any:
    return dm.DirectionModel(seed=7).fit(parents, [True] * len(parents))


def _symmetric_row(seed: int = 0) -> np.ndarray:
    """A row equal to its own swap: ab block == ba block, every diff 0."""
    x = np.random.default_rng(seed).normal(0.0, 1.0, (1, WIDTH))
    for name, j in COL.items():
        if name.startswith("ba_"):
            x[0, j] = x[0, COL["ab_" + name[3:]]]
        elif name.startswith("diff_"):
            x[0, j] = 0.0
    return x


# --------------------------------------------------------------------------- model


def test_directions_constant() -> None:
    assert tuple(dm.DIRECTIONS) == ("A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED")


def test_output_shape_dtype_range(model: Any, parents: np.ndarray) -> None:
    p = model.predict(parents)
    assert p.shape == (len(parents),)
    assert p.dtype == np.float64
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_feature_names_stored(model: Any) -> None:
    assert tuple(model.feature_names) == NAMES


def test_learns_direction(model: Any, parents: np.ndarray) -> None:
    assert np.mean(model.predict(parents) > 0.5) >= 0.95
    assert np.mean(model.predict(rm.swap_features(parents)) < 0.5) >= 0.95


def test_swap_flips_the_answer(model: Any, parents: np.ndarray) -> None:
    p = model.predict(parents)
    q = model.predict(rm.swap_features(parents))
    np.testing.assert_allclose(q, 1.0 - p, atol=1e-12, rtol=0)


def test_identical_tables_give_exactly_half(model: Any) -> None:
    row = _symmetric_row()
    np.testing.assert_array_equal(rm.swap_features(row), row)  # helper sanity
    assert model.predict(row)[0] == 0.5
    a = tbl(named("x", range(1, 81)), named("y", range(500, 530)), n_rows=800)
    ab, ba = aligned(a, a)
    real = np.array([list(pf.pair_features(a, a, ab, ba).values())])
    p = model.predict(real)
    assert p[0] == 0.5
    assert dm.decide(p, 0.5) == ["UNDETERMINED"]


def test_uses_the_targets(parents: np.ndarray) -> None:
    flipped = dm.DirectionModel(seed=7).fit(parents, [False] * len(parents))
    assert np.mean(flipped.predict(parents) < 0.5) >= 0.95


def test_mixed_targets(parents: np.ndarray) -> None:
    # Half the rows given as (child, parent): the same pairs, so predictions agree.
    n = len(parents)
    half = np.arange(n) % 2 == 1
    mixed = parents.copy()
    mixed[half] = rm.swap_features(parents[half])
    m = dm.DirectionModel(seed=7).fit(mixed, [not h for h in half])
    p = m.predict(parents)
    assert np.mean(p > 0.5) >= 0.95


def test_fit_returns_self_and_leaves_input_alone(parents: np.ndarray) -> None:
    before = parents.copy()
    m = dm.DirectionModel(seed=1)
    assert m.fit(parents, [True] * len(parents)) is m
    np.testing.assert_array_equal(parents, before)


def test_nan_features_accepted(parents: np.ndarray) -> None:
    x = parents.copy()
    x[::2, COL["ab_row_containment"]] = np.nan
    p = dm.DirectionModel(seed=7).fit(x, [True] * len(x)).predict(x)
    assert np.all(np.isfinite(p))


def test_repeatable_seeded_picklable(model: Any, parents: np.ndarray) -> None:
    again = dm.DirectionModel(seed=7).fit(parents, [True] * len(parents))
    np.testing.assert_array_equal(model.predict(parents), again.predict(parents))
    other = dm.DirectionModel(seed=8).fit(parents, [True] * len(parents))
    assert not np.array_equal(model.predict(parents), other.predict(parents))
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(model.predict(parents), clone.predict(parents))


def test_predict_empty(model: Any) -> None:
    p = model.predict(np.zeros((0, WIDTH)))
    assert p.shape == (0,)


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        dm.DirectionModel().predict(np.zeros((1, WIDTH)))


def test_predict_wrong_width_raises(model: Any) -> None:
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, WIDTH - 1)))


@pytest.mark.parametrize(
    ("x", "a_is_parent"),
    [
        (np.zeros((3, WIDTH - 1)), [True] * 3),
        (np.zeros(WIDTH), [True]),
        (np.zeros((0, WIDTH)), []),
        (np.zeros((3, WIDTH)), [True] * 2),
    ],
    ids=["width", "1-D", "empty", "length"],
)
def test_fit_rejects_bad_input(x: np.ndarray, a_is_parent: list[bool]) -> None:
    with pytest.raises(ValueError):
        dm.DirectionModel().fit(x, a_is_parent)


# --------------------------------------------------------------------------- decide


def test_decide_basic() -> None:
    p = np.array([0.9, 0.7, 0.69, 0.5, 0.31, 0.3, 0.1, 1.0, 0.0])
    before = p.copy()
    assert dm.decide(p, 0.7) == [
        "A_IS_PARENT",
        "A_IS_PARENT",
        "UNDETERMINED",
        "UNDETERMINED",
        "UNDETERMINED",
        "B_IS_PARENT",
        "B_IS_PARENT",
        "A_IS_PARENT",
        "B_IS_PARENT",
    ]
    np.testing.assert_array_equal(p, before)


def test_decide_half_is_undetermined_even_at_half() -> None:
    assert dm.decide(np.array([0.5, 0.51, 0.49]), 0.5) == [
        "UNDETERMINED",
        "A_IS_PARENT",
        "B_IS_PARENT",
    ]


def test_decide_threshold_one() -> None:
    assert dm.decide(np.array([1.0, 0.999, 0.0, 0.001]), 1.0) == [
        "A_IS_PARENT",
        "UNDETERMINED",
        "B_IS_PARENT",
        "UNDETERMINED",
    ]


def test_decide_empty() -> None:
    assert dm.decide(np.zeros(0), 0.8) == []


@pytest.mark.parametrize("threshold", [0.49, 1.01, -1.0])
def test_decide_rejects_bad_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        dm.decide(np.array([0.6]), threshold)


@pytest.mark.parametrize(
    "p",
    [np.array([1.2]), np.array([-0.1]), np.array([np.nan]), np.array([[0.6]])],
    ids=["above", "below", "nan", "2-D"],
)
def test_decide_rejects_bad_p(p: np.ndarray) -> None:
    with pytest.raises(ValueError):
        dm.decide(p, 0.7)
