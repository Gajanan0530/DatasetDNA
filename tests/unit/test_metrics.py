"""Unit tests for eval/metrics.py (OWNER). See docs/contracts/metrics.md."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
mt = import_owner_module("eval.metrics")

A, B, U = "A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED"


# --------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert mt.DIRECTIONS == (A, B)
    assert mt.UNDETERMINED == U
    assert mt.N_BOOT == 1000
    assert mt.LEVEL == 0.95


# --------------------------------------------------------------------------- binary


def test_binary_scores_hand_example() -> None:
    s = mt.binary_scores(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (s.n, s.positives, s.predicted) == (4, 2, 2)
    assert (s.tp, s.fp, s.fn, s.tn) == (1, 1, 1, 1)
    assert s.precision == 0.5 and s.recall == 0.5 and s.f1 == 0.5


def test_binary_scores_field_order() -> None:
    names = [f.name for f in dataclasses.fields(mt.BinaryScores)]
    assert names == [
        "n",
        "positives",
        "predicted",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        mt.binary_scores(np.array([1]), np.array([1])).n = 2


def test_binary_scores_all_negative_is_undefined() -> None:
    s = mt.binary_scores(np.array([0, 0]), np.array([0, 0]))
    assert s.precision is None and s.recall is None and s.f1 is None
    assert s.tn == 2


def test_binary_scores_missed_positives_f1_zero() -> None:
    s = mt.binary_scores(np.array([1, 1]), np.array([0, 0]))
    assert s.precision is None
    assert s.recall == 0.0 and s.f1 == 0.0


def test_binary_scores_false_alarms_only() -> None:
    s = mt.binary_scores(np.array([0, 0]), np.array([1, 0]))
    assert s.precision == 0.0 and s.recall is None and s.f1 == 0.0


def test_binary_scores_empty() -> None:
    s = mt.binary_scores(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    assert (s.n, s.tp, s.fp, s.fn, s.tn) == (0, 0, 0, 0, 0)
    assert s.precision is None and s.recall is None and s.f1 is None


def test_binary_scores_accepts_bools_and_returns_python_types() -> None:
    s = mt.binary_scores(np.array([True, False, True]), np.array([True, True, True]))
    assert type(s.tp) is int and type(s.n) is int
    assert type(s.precision) is float and type(s.f1) is float
    assert s.precision == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([1, 0], [1, 0, 1]),
        ([1], [1, 0, 1]),
        ([1, 2], [1, 0]),
        ([1, 0], [0.5, 1]),
        ([1, np.nan], [1, 0]),
        ([[1, 0]], [[1, 0]]),
    ],
)
def test_binary_scores_rejects_bad_input(y_true: list[float], y_pred: list[float]) -> None:
    with pytest.raises(ValueError):
        mt.binary_scores(np.array(y_true), np.array(y_pred))


def test_binary_scores_does_not_modify_inputs() -> None:
    y, p = np.array([1, 0, 1]), np.array([0, 0, 1])
    y0, p0 = y.copy(), p.copy()
    mt.binary_scores(y, p)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(p, p0)


# --------------------------------------------------------------------------- per label


def test_per_label_scores_and_macro() -> None:
    y = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]])
    p = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]])
    out = mt.per_label_scores(y, p, ["x", "y", "z"])
    assert list(out) == ["x", "y", "z"]
    assert out["x"].f1 == pytest.approx(2 / 3)
    assert out["y"].f1 == pytest.approx(2 / 3)
    assert out["z"].f1 is None
    assert mt.macro_f1(out) == pytest.approx(2 / 3)


def test_per_label_scores_rejects_bad_shapes_and_labels() -> None:
    y = np.zeros((3, 2), dtype=int)
    with pytest.raises(ValueError):
        mt.per_label_scores(y, y, ["only"])
    with pytest.raises(ValueError):
        mt.per_label_scores(y, y, ["a", "a"])
    with pytest.raises(ValueError):
        mt.per_label_scores(np.zeros(3, dtype=int), np.zeros(3, dtype=int), ["a"])
    with pytest.raises(ValueError):
        mt.per_label_scores(y, np.zeros((3, 3), dtype=int), ["a", "b"])


def test_macro_f1_empty_and_all_undefined() -> None:
    assert mt.macro_f1({}) is None
    s = mt.binary_scores(np.array([0]), np.array([0]))
    assert mt.macro_f1({"a": s, "b": s}) is None


# --------------------------------------------------------------------------- direction


def test_direction_scores_hand_example() -> None:
    d = mt.direction_scores([A, U, B, A], [A, A, A, A])
    assert (d.n, d.decided, d.correct) == (4, 3, 2)
    assert d.accuracy == pytest.approx(2 / 3)
    assert d.abstain_rate == 0.25
    assert [f.name for f in dataclasses.fields(mt.DirectionScores)] == [
        "n",
        "decided",
        "correct",
        "accuracy",
        "abstain_rate",
    ]


def test_direction_scores_all_abstain_and_empty() -> None:
    d = mt.direction_scores([U, U], [A, B])
    assert d.accuracy is None and d.abstain_rate == 1.0
    e = mt.direction_scores([], [])
    assert e.accuracy is None and e.abstain_rate is None and e.n == 0


def test_direction_scores_b_truth() -> None:
    d = mt.direction_scores([B, A], [B, B])
    assert d.correct == 1 and d.accuracy == 0.5 and d.abstain_rate == 0.0


@pytest.mark.parametrize(
    ("decisions", "truth"),
    [([A], [A, A]), (["maybe"], [A]), ([A], [U]), ([A], ["a_is_parent"])],
)
def test_direction_scores_rejects_bad_input(decisions: list[str], truth: list[str]) -> None:
    with pytest.raises(ValueError):
        mt.direction_scores(decisions, truth)


# --------------------------------------------------------------------------- folds


def test_fold_summary_hand_example() -> None:
    f = mt.fold_summary([0.8, None, 0.6])
    assert f.mean == pytest.approx(0.7) and f.std == pytest.approx(0.1) and f.n_folds == 2


def test_fold_summary_edges() -> None:
    assert mt.fold_summary([]) == mt.FoldSummary(mean=None, std=None, n_folds=0)
    assert mt.fold_summary([None, None]).mean is None
    one = mt.fold_summary([0.4])
    assert one.mean == 0.4 and one.std == 0.0 and one.n_folds == 1
    with pytest.raises(ValueError):
        mt.fold_summary([0.5, math.nan])
    with pytest.raises(ValueError):
        mt.fold_summary([math.inf])


def test_fold_summary_matches_numpy_population_std() -> None:
    vals = [0.91, 0.87, 0.95, 0.9, 0.88]
    f = mt.fold_summary(vals)
    assert f.mean == pytest.approx(float(np.mean(vals)))
    assert f.std == pytest.approx(float(np.std(vals)))


# --------------------------------------------------------------------------- bootstrap


def _reference(
    metric: Callable[[np.ndarray], float | None],
    groups: Sequence[str],
    seed: int,
    n_boot: int,
    level: float,
) -> tuple[float | None, float | None, float | None, int]:
    """The contract's algorithm, step by step (section 7)."""
    est = metric(np.arange(len(groups)))
    names = sorted(set(groups))
    rows = {g: [i for i, h in enumerate(groups) if h == g] for g in names}
    rng = np.random.default_rng(seed)
    valid = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(names), size=len(names))
        idx = np.array([i for k in picks for i in rows[names[k]]], dtype=np.intp)
        v = metric(idx)
        if v is not None:
            valid.append(v)
    if not valid:
        return est, None, None, 0
    lo = float(np.percentile(valid, 100 * (1 - level) / 2))
    hi = float(np.percentile(valid, 100 * (1 + level) / 2))
    return est, lo, hi, len(valid)


def _score(value: object) -> float | None:
    assert value is None or isinstance(value, float)
    return value


def _data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(3)
    groups = [f"base{i % 7}" for i in range(60)]
    y = rng.random(60) < 0.6
    p = np.where(rng.random(60) < 0.8, y, ~y)
    return y, p, groups


def test_group_bootstrap_follows_the_algorithm() -> None:
    y, p, groups = _data()

    def f1(idx: np.ndarray) -> float | None:
        return _score(mt.binary_scores(y[idx], p[idx]).f1)

    got = mt.group_bootstrap(f1, groups, seed=11, n_boot=200, level=0.9)
    est, lo, hi, n_valid = _reference(f1, groups, 11, 200, 0.9)
    assert got.estimate == pytest.approx(est)
    assert got.low == pytest.approx(lo) and got.high == pytest.approx(hi)
    assert (got.n_boot, got.n_valid, got.level) == (200, n_valid, 0.9)
    assert type(got.low) is float and type(got.high) is float


def test_group_bootstrap_field_order_and_defaults() -> None:
    assert [f.name for f in dataclasses.fields(mt.BootstrapCI)] == [
        "estimate",
        "low",
        "high",
        "level",
        "n_boot",
        "n_valid",
    ]
    y, _, groups = _data()
    got = mt.group_bootstrap(lambda idx: float(y[idx].mean()), groups, seed=1)
    assert got.n_boot == 1000 and got.level == 0.95 and got.n_valid == 1000


def test_group_bootstrap_resamples_whole_groups() -> None:
    groups = ["g1", "g1", "g2", "g2", "g2"]
    seen: list[list[int]] = []

    def record(idx: np.ndarray) -> float:
        seen.append(idx.tolist())
        return 0.0

    mt.group_bootstrap(record, groups, seed=0, n_boot=30)
    assert seen[0] == [0, 1, 2, 3, 4]  # the estimate, all rows in order
    for idx in seen[1:]:
        assert idx in ([0, 1, 0, 1], [0, 1, 2, 3, 4], [2, 3, 4, 0, 1], [2, 3, 4, 2, 3, 4])
    assert all(np.asarray(i).dtype.kind == "i" for i in seen)


def test_group_bootstrap_one_group_gives_a_point_interval() -> None:
    y = np.array([1.0, 0.0, 1.0, 1.0])
    got = mt.group_bootstrap(lambda idx: float(y[idx].mean()), ["only"] * 4, seed=5, n_boot=50)
    assert got.estimate == got.low == got.high == 0.75


def test_group_bootstrap_skips_undefined_and_counts() -> None:
    groups = ["pos", "neg"]
    y = np.array([1, 0])

    def recall(idx: np.ndarray) -> float | None:
        return _score(mt.binary_scores(y[idx], y[idx]).recall)

    got = mt.group_bootstrap(recall, groups, seed=2, n_boot=400)
    # A redraw of "neg" twice has no positive: recall undefined, skipped.
    assert 0 < got.n_valid < 400
    assert got.low == got.high == 1.0


def test_group_bootstrap_all_undefined() -> None:
    got = mt.group_bootstrap(lambda idx: None, ["a", "b"], seed=0, n_boot=10)
    assert got.estimate is None and got.low is None and got.high is None
    assert got.n_valid == 0


def test_group_bootstrap_is_seeded() -> None:
    y, p, groups = _data()

    def f1(idx: np.ndarray) -> float | None:
        return _score(mt.binary_scores(y[idx], p[idx]).f1)

    one = mt.group_bootstrap(f1, groups, seed=4, n_boot=100)
    two = mt.group_bootstrap(f1, groups, seed=4, n_boot=100)
    other = mt.group_bootstrap(f1, groups, seed=5, n_boot=100)
    assert one == two
    assert (one.low, one.high) != (other.low, other.high)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_boot": 0},
        {"n_boot": True},
        {"n_boot": 10.0},
        {"level": 0.0},
        {"level": 1.0},
        {"level": 1.5},
    ],
)
def test_group_bootstrap_rejects_bad_arguments(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        mt.group_bootstrap(lambda idx: 0.0, ["a", "b"], seed=0, **kwargs)


def test_group_bootstrap_rejects_empty_groups_and_nan_scores() -> None:
    with pytest.raises(ValueError):
        mt.group_bootstrap(lambda idx: 0.0, [], seed=0)
    with pytest.raises(ValueError):
        mt.group_bootstrap(lambda idx: math.nan, ["a", "b"], seed=0, n_boot=5)


def test_group_bootstrap_orders_groups_by_sorted_name() -> None:
    # Groups first appear as "z" then "a"; the contract orders them "a", "z".
    groups = ["z", "z", "a", "m", "a", "m", "z"]

    def order_sensitive(idx: np.ndarray) -> float:
        # Differs for almost any change in which rows come in which order.
        return float(np.dot(idx, np.arange(1, len(idx) + 1)))

    got = mt.group_bootstrap(order_sensitive, groups, seed=8, n_boot=40, level=0.8)
    est, lo, hi, _ = _reference(order_sensitive, groups, 8, 40, 0.8)
    assert got.estimate == est and got.low == pytest.approx(lo) and got.high == pytest.approx(hi)
