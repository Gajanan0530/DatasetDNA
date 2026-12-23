"""Unit tests for datasetdna/models/train.py (OWNER).

See docs/contracts/train.md.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from tests.owner import import_owner_module
from tests.relation_helpers import NAMES, synthetic

pytestmark = pytest.mark.owner_pending
tr = import_owner_module("datasetdna.models.train")
rm = import_owner_module("datasetdna.models.relation")
dm = import_owner_module("datasetdna.models.direction")
cal = import_owner_module("datasetdna.models.calibrate")

SEED = 11
N_GROUPS = 12


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, list[str], list[frozenset[str]], list[str]]:
    x, edge, labels = synthetic(n_per_edge=60, seed=4)
    groups = [f"base{i % N_GROUPS}" for i in range(len(edge))]
    return x, edge, labels, groups


@pytest.fixture(scope="module")
def trained(data: Any) -> tuple[Any, Any]:
    x, edge, labels, groups = data
    return tr.train_final(x, edge, labels, groups, code_sha="abc123", seed=SEED)


def _parent(edge: list[str]) -> np.ndarray:
    return np.array([e == "PARENT_OF" for e in edge])


# --------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert tr.N_FOLDS == 5
    assert tr.MAX_ABSTAIN == 0.20
    assert tr.BUNDLE_VERSION == 1
    assert len(tr.THRESHOLDS) == 51
    assert tr.THRESHOLDS[0] == 0.5 and tr.THRESHOLDS[-1] == 1.0 and tr.THRESHOLDS[7] == 0.57


# --------------------------------------------------------------------------- folds


def test_folds_follow_seeded_group_kfold(trained: Any, data: Any) -> None:
    x, _, _, groups = data
    _, oof = trained
    expected = np.full(len(groups), -1)
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, test) in enumerate(splitter.split(x, groups=groups)):
        expected[test] = k
    np.testing.assert_array_equal(oof.fold, expected)
    for g in set(groups):
        assert len({int(oof.fold[i]) for i, h in enumerate(groups) if h == g}) == 1


def test_fold_zero_raw_matches_manual_fit(trained: Any, data: Any) -> None:
    x, edge, labels, _ = data
    _, oof = trained
    test = oof.fold == 0
    train = ~test
    idx = np.flatnonzero(train)
    rel = rm.RelationModel(seed=SEED).fit(
        x[train], [edge[i] for i in idx], [labels[i] for i in idx]
    )
    out = rel.predict(x[test])
    np.testing.assert_array_equal(oof.p_edge[test], out.p_edge)
    np.testing.assert_array_equal(oof.p_related[test], out.p_related)
    np.testing.assert_array_equal(oof.p_labels[test], out.p_labels)
    par = _parent(edge)
    d = dm.DirectionModel(seed=SEED).fit(x[train & par], [True] * int((train & par).sum()))
    np.testing.assert_array_equal(oof.p_direction[test & par], d.predict(x[test & par]))


def test_direction_nan_outside_parent_rows(trained: Any, data: Any) -> None:
    _, edge, _, _ = data
    _, oof = trained
    par = _parent(edge)
    assert np.all(np.isnan(oof.p_direction[~par])) and np.all(np.isnan(oof.cal_direction[~par]))
    assert np.all(np.isfinite(oof.p_direction[par])) and np.all(np.isfinite(oof.cal_direction[par]))


def test_cross_fitted_calibration_fold_zero(trained: Any, data: Any) -> None:
    _, edge, labels, _ = data
    _, oof = trained
    k0, others = oof.fold == 0, oof.fold != 0
    par = _parent(edge)
    y_rel = np.array([e != "UNRELATED" for e in edge])
    c = cal.PlattCalibrator().fit(oof.p_related[others], y_rel[others])
    np.testing.assert_array_equal(oof.cal_related[k0], c.transform(oof.p_related[k0]))
    j = rm.LABELS.index("NUMERIC_TRANSFORM")
    y_lab = np.array(["NUMERIC_TRANSFORM" in lab for lab in labels])
    cl = cal.PlattCalibrator().fit(oof.p_labels[others & par, j], y_lab[others & par])
    np.testing.assert_array_equal(oof.cal_labels[k0, j], cl.transform(oof.p_labels[k0, j]))
    cd = cal.PlattCalibrator(symmetric=True).fit(
        oof.p_direction[others & par], np.ones(int((others & par).sum()), dtype=int)
    )
    np.testing.assert_array_equal(
        oof.cal_direction[k0 & par], cd.transform(oof.p_direction[k0 & par])
    )


def test_unfittable_label_keeps_raw(trained: Any) -> None:
    _, oof = trained
    # No parent row has EXACT_COPY; every parent row has ROW_SUBSET: both models are constants.
    for name in ("EXACT_COPY", "ROW_SUBSET"):
        j = rm.LABELS.index(name)
        np.testing.assert_array_equal(oof.cal_labels[:, j], oof.p_labels[:, j])


def test_repeatable(trained: Any, data: Any) -> None:
    x, edge, labels, groups = data
    _, oof = trained
    again = tr.cross_validate(x, edge, labels, groups, seed=SEED)
    np.testing.assert_array_equal(again.cal_related, oof.cal_related)
    np.testing.assert_array_equal(again.cal_direction, oof.cal_direction)


@pytest.mark.parametrize(
    ("kind", "n_folds"),
    [("groups-length", 5), ("too-few-groups", 5), ("one-fold", 1)],
)
def test_cross_validate_rejects_bad_input(data: Any, kind: str, n_folds: int) -> None:
    x, edge, labels, groups = data
    if kind == "groups-length":
        groups = groups[:-1]
    elif kind == "too-few-groups":
        groups = [f"g{i % 4}" for i in range(len(edge))]
    with pytest.raises(ValueError):
        tr.cross_validate(x, edge, labels, groups, seed=SEED, n_folds=n_folds)


# --------------------------------------------------------------------------- threshold


def test_choose_threshold_highest_within_budget() -> None:
    # 10 chances: abstain rate at t is the share with p < t (all p > 0.5).
    p = np.array([0.55, 0.62, 0.71, 0.74, 0.80, 0.85, 0.90, 0.93, 0.97, 0.99])
    # t = 0.71: abstain 2/10 = 0.2 (ok); t = 0.72: abstain 3/10 (too many).
    assert tr.choose_threshold(p) == 0.71
    assert tr.choose_threshold(p, max_abstain=0.0) == 0.55
    assert tr.choose_threshold(p, max_abstain=1.0) == 1.0


def test_choose_threshold_counts_both_sides() -> None:
    # B-side chances count as decided too. At t = 0.85 only 0.3 abstains (1/5);
    # at t = 0.86, 0.15 and 0.85 also abstain.
    p = np.array([0.1, 0.15, 0.3, 0.85, 0.9])
    assert tr.choose_threshold(p, max_abstain=0.2) == 0.85


def test_choose_threshold_falls_back_to_half() -> None:
    p = np.array([0.5, 0.5, 0.5, 0.9, 0.95])  # 60% exactly 0.5: never within 0.20
    assert tr.choose_threshold(p) == 0.5


@pytest.mark.parametrize(
    ("p", "max_abstain"),
    [
        (np.zeros(0), 0.2),
        (np.array([[0.6]]), 0.2),
        (np.array([np.nan]), 0.2),
        (np.array([1.2]), 0.2),
        (np.array([0.6]), -0.1),
        (np.array([0.6]), 1.5),
    ],
    ids=["empty", "2-D", "nan", "above-one", "budget-below", "budget-above"],
)
def test_choose_threshold_rejects_bad_input(p: np.ndarray, max_abstain: float) -> None:
    with pytest.raises(ValueError):
        tr.choose_threshold(p, max_abstain=max_abstain)


# --------------------------------------------------------------------------- final bundle


def test_bundle_fields(trained: Any, data: Any) -> None:
    x, edge, labels, _ = data
    bundle, oof = trained
    par = _parent(edge)
    assert bundle.feature_names == NAMES
    assert bundle.seed == SEED and bundle.code_sha == "abc123"
    assert bundle.threshold == tr.choose_threshold(oof.cal_direction[par])
    assert bundle.threshold in tr.THRESHOLDS
    assert len(bundle.cal_labels) == 8
    assert bundle.cal_labels[rm.LABELS.index("EXACT_COPY")] is None
    assert bundle.cal_labels[rm.LABELS.index("NUMERIC_TRANSFORM")] is not None
    y_rel = np.array([e != "UNRELATED" for e in edge])
    c = cal.PlattCalibrator().fit(oof.p_related, y_rel)
    assert bundle.cal_related.a_ == c.a_ and bundle.cal_related.b_ == c.b_
    cd = cal.PlattCalibrator(symmetric=True).fit(oof.p_direction[par], np.ones(int(par.sum())))
    assert bundle.cal_direction.a_ == cd.a_ and bundle.cal_direction.b_ == 0.0
    full = rm.RelationModel(seed=SEED).fit(x, edge, labels)
    np.testing.assert_array_equal(bundle.relation.predict(x).p_edge, full.predict(x).p_edge)
    d = dm.DirectionModel(seed=SEED).fit(x[par], [True] * int(par.sum()))
    np.testing.assert_array_equal(bundle.direction.predict(x), d.predict(x))


def test_predict(trained: Any, data: Any) -> None:
    x, _, _, _ = data
    bundle, _ = trained
    out = tr.predict(bundle, x)
    raw = bundle.relation.predict(x)
    n = len(x)
    assert out.p_edge.shape == (n, 3) and out.p_labels.shape == (n, 8)
    np.testing.assert_array_equal(out.p_edge, raw.p_edge)
    np.testing.assert_array_equal(out.p_related, bundle.cal_related.transform(raw.p_related))
    for j, c in enumerate(bundle.cal_labels):
        want = raw.p_labels[:, j] if c is None else c.transform(raw.p_labels[:, j])
        np.testing.assert_array_equal(out.p_labels[:, j], want)
    pd_ = bundle.cal_direction.transform(bundle.direction.predict(x))
    np.testing.assert_array_equal(out.p_direction, pd_)
    assert out.direction == dm.decide(pd_, bundle.threshold)


def test_predict_is_order_free(trained: Any, data: Any) -> None:
    x, _, _, _ = data
    bundle, _ = trained
    a = tr.predict(bundle, x)
    b = tr.predict(bundle, rm.swap_features(x))
    np.testing.assert_array_equal(a.p_related, b.p_related)
    np.testing.assert_allclose(b.p_direction, 1.0 - a.p_direction, atol=1e-12, rtol=0)
    mirror = {"A_IS_PARENT": "B_IS_PARENT", "B_IS_PARENT": "A_IS_PARENT"}
    for da, db in zip(a.direction, b.direction, strict=True):
        assert db == mirror.get(da, da) or "UNDETERMINED" in (da, db)


def test_predict_refuses_other_feature_names(trained: Any, data: Any) -> None:
    import dataclasses

    x, _, _, _ = data
    bundle, _ = trained
    stale = dataclasses.replace(bundle, feature_names=(*bundle.feature_names[1:], "extra"))
    with pytest.raises(ValueError):
        tr.predict(stale, x)


# --------------------------------------------------------------------------- save and load


def test_save_load_roundtrip(trained: Any, data: Any, tmp_path: Path) -> None:
    x, _, _, _ = data
    bundle, _ = trained
    path = tmp_path / "bundle.pkl"
    tr.save(bundle, path)
    side = json.loads((tmp_path / "bundle.pkl.json").read_text())
    assert side["bundle_version"] == 1
    assert side["feature_names"] == list(NAMES)
    assert side["seed"] == SEED and side["code_sha"] == "abc123"
    assert side["threshold"] == bundle.threshold
    assert set(side["versions"]) >= {"python", "numpy", "xgboost", "sklearn"}
    loaded = tr.load(path)
    a, b = tr.predict(bundle, x), tr.predict(loaded, x)
    np.testing.assert_array_equal(a.p_related, b.p_related)
    np.testing.assert_array_equal(a.p_labels, b.p_labels)
    np.testing.assert_array_equal(a.p_direction, b.p_direction)
    assert a.direction == b.direction


def _write(tmp_path: Path, sidecar: dict[str, Any] | None, payload: bytes) -> Path:
    path = tmp_path / "bundle.pkl"
    path.write_bytes(payload)
    if sidecar is not None:
        (tmp_path / "bundle.pkl.json").write_text(json.dumps(sidecar))
    return path


def test_load_checks_sidecar_before_unpickling(tmp_path: Path) -> None:
    garbage = b"not a pickle at all"
    good = {"bundle_version": 1, "feature_names": list(NAMES)}
    with pytest.raises(ValueError):
        tr.load(_write(tmp_path, {**good, "feature_names": [*NAMES[1:], "x"]}, garbage))
    with pytest.raises(ValueError):
        tr.load(_write(tmp_path, {**good, "bundle_version": 2}, garbage))


def test_load_missing_sidecar(tmp_path: Path, trained: Any) -> None:
    path = tmp_path / "bundle.pkl"
    path.write_bytes(pickle.dumps(trained[0]))
    with pytest.raises(FileNotFoundError):
        tr.load(path)


def test_load_rejects_wrong_object(tmp_path: Path) -> None:
    good = {"bundle_version": 1, "feature_names": list(NAMES)}
    with pytest.raises(ValueError):
        tr.load(_write(tmp_path, good, pickle.dumps({"not": "a bundle"})))
