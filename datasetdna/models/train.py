"""Cross-validate the relation and direction models by base dataset, calibrate
their out-of-fold chances, pick the direction threshold, train and freeze the
final bundle, and load and score with it.

Contract: docs/contracts/train.md (v1.0).

Design choices (D-044):
1. Cross-fitted calibration: for each fold, the calibrators are fitted on
   the *other* folds' out-of-fold chances, so the calibrated numbers this
   module hands to the validation report are never measured on the data a
   calibrator was fitted on (loop 11's Q1). The final calibrators, used in
   the saved bundle, are then fitted on every out-of-fold chance.
2. Threshold: the highest of ``THRESHOLDS`` whose abstain rate is at most
   ``MAX_ABSTAIN``, chosen on cross-fitted calibrated out-of-fold direction
   chances. Falls back to 0.5 (the lowest abstain rate possible) if nothing
   qualifies.
3. One pickle file plus a JSON sidecar. ``load`` reads and checks the
   sidecar's version and feature list *before* unpickling anything, and
   ``predict`` refuses a bundle whose feature list differs from today's
   ``FEATURE_NAMES``.

Pickle runs arbitrary code when loading: only ever ``load`` a bundle this
project saved with ``save``.
"""

from __future__ import annotations

import json
import pickle
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import sklearn
import xgboost
from sklearn.model_selection import GroupKFold

from datasetdna.features.pair_features import FEATURE_NAMES
from datasetdna.models.calibrate import PlattCalibrator
from datasetdna.models.direction import DirectionModel, decide
from datasetdna.models.relation import LABELS, RelationModel

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

N_FOLDS = 5
MAX_ABSTAIN = 0.20
THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.01 * i, 2) for i in range(51))
BUNDLE_VERSION = 1

_WIDTH = len(FEATURE_NAMES)
_N_LABELS = len(LABELS)


@dataclass(frozen=True)
class OOFPredictions:
    fold: np.ndarray
    p_edge: np.ndarray
    p_related: np.ndarray
    p_labels: np.ndarray
    p_direction: np.ndarray
    cal_related: np.ndarray
    cal_labels: np.ndarray
    cal_direction: np.ndarray


def cross_validate(
    features: np.ndarray,
    edge: Sequence[str],
    labels: Sequence[Collection[str]],
    groups: Sequence[str],
    *,
    seed: int = 0,
    n_folds: int = N_FOLDS,
) -> OOFPredictions:
    edge_list = list(edge)
    labels_list = list(labels)
    groups_list = list(groups)
    features_arr = np.asarray(features, dtype=np.float64)
    n = features_arr.shape[0]

    if len(groups_list) != n:
        raise ValueError(f"len(groups) ({len(groups_list)}) must equal n ({n})")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds!r}")
    n_distinct = len({*groups_list})
    if n_distinct < n_folds:
        raise ValueError(f"need at least {n_folds} distinct groups, got {n_distinct}")

    is_parent = np.array([e == "PARENT_OF" for e in edge_list])
    y_related = np.array([e != "UNRELATED" for e in edge_list])
    y_labels = np.array([[label in labs for label in LABELS] for labs in labels_list], dtype=bool)

    fold = np.full(n, -1, dtype=np.intp)
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(splitter.split(features_arr, groups=groups_list)):
        fold[test_idx] = k

    p_edge = np.zeros((n, 3), dtype=np.float64)
    p_related = np.zeros(n, dtype=np.float64)
    p_labels = np.zeros((n, _N_LABELS), dtype=np.float64)
    p_direction = np.full(n, np.nan, dtype=np.float64)

    for k in range(n_folds):
        test_mask = fold == k
        train_mask = ~test_mask
        train_idx = np.flatnonzero(train_mask)

        rel = RelationModel(seed=seed).fit(
            features_arr[train_mask],
            [edge_list[i] for i in train_idx],
            [labels_list[i] for i in train_idx],
        )
        out = rel.predict(features_arr[test_mask])
        p_edge[test_mask] = out.p_edge
        p_related[test_mask] = out.p_related
        p_labels[test_mask] = out.p_labels

        train_par = train_mask & is_parent
        test_par = test_mask & is_parent
        if np.any(train_par):
            direction = DirectionModel(seed=seed).fit(
                features_arr[train_par], [True] * int(train_par.sum())
            )
            if np.any(test_par):
                p_direction[test_par] = direction.predict(features_arr[test_par])

    cal_related = np.zeros(n, dtype=np.float64)
    cal_labels = p_labels.copy()
    cal_direction = np.full(n, np.nan, dtype=np.float64)

    for k in range(n_folds):
        test_mask = fold == k
        others = ~test_mask
        others_par = others & is_parent
        test_par = test_mask & is_parent

        related_cal = PlattCalibrator().fit(p_related[others], y_related[others])
        cal_related[test_mask] = related_cal.transform(p_related[test_mask])

        for j in range(_N_LABELS):
            try:
                label_cal = PlattCalibrator().fit(p_labels[others_par, j], y_labels[others_par, j])
            except ValueError:
                cal_labels[test_mask, j] = p_labels[test_mask, j]
            else:
                cal_labels[test_mask, j] = label_cal.transform(p_labels[test_mask, j])

        if np.any(others_par) and np.any(test_par):
            direction_cal = PlattCalibrator(symmetric=True).fit(
                p_direction[others_par], np.ones(int(others_par.sum()), dtype=int)
            )
            cal_direction[test_par] = direction_cal.transform(p_direction[test_par])

    return OOFPredictions(
        fold=fold,
        p_edge=p_edge,
        p_related=p_related,
        p_labels=p_labels,
        p_direction=p_direction,
        cal_related=cal_related,
        cal_labels=cal_labels,
        cal_direction=cal_direction,
    )


def choose_threshold(p_direction: np.ndarray, max_abstain: float = MAX_ABSTAIN) -> float:
    arr = np.asarray(p_direction)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"p_direction must be a non-empty 1-D array, got shape {arr.shape!r}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("p_direction must hold only finite values")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("p_direction must hold only values in [0, 1]")
    if not (0.0 <= max_abstain <= 1.0):
        raise ValueError(f"max_abstain must be in [0, 1], got {max_abstain!r}")

    n = arr.shape[0]
    best = 0.5
    for t in THRESHOLDS:
        decided = decide(arr, t)
        abstain_rate = sum(d == "UNDETERMINED" for d in decided) / n
        if abstain_rate <= max_abstain:
            best = t
    return best


@dataclass(frozen=True)
class Bundle:
    relation: RelationModel
    direction: DirectionModel
    cal_related: PlattCalibrator
    cal_labels: tuple[PlattCalibrator | None, ...]
    cal_direction: PlattCalibrator
    threshold: float
    feature_names: tuple[str, ...]
    seed: int
    code_sha: str


def _fit_final_calibrators(
    oof: OOFPredictions, edge_list: list[str], labels_list: list[Collection[str]]
) -> tuple[PlattCalibrator, tuple[PlattCalibrator | None, ...], PlattCalibrator]:
    is_parent = np.array([e == "PARENT_OF" for e in edge_list])
    y_related = np.array([e != "UNRELATED" for e in edge_list])

    cal_related = PlattCalibrator().fit(oof.p_related, y_related)

    cal_labels: list[PlattCalibrator | None] = []
    for j, label in enumerate(LABELS):
        y_lab = np.array([label in labs for labs in labels_list])
        try:
            label_cal = PlattCalibrator().fit(oof.p_labels[is_parent, j], y_lab[is_parent])
        except ValueError:
            cal_labels.append(None)
        else:
            cal_labels.append(label_cal)

    cal_direction = PlattCalibrator(symmetric=True).fit(
        oof.p_direction[is_parent], np.ones(int(is_parent.sum()), dtype=int)
    )
    return cal_related, tuple(cal_labels), cal_direction


def train_final(
    features: np.ndarray,
    edge: Sequence[str],
    labels: Sequence[Collection[str]],
    groups: Sequence[str],
    *,
    code_sha: str,
    seed: int = 0,
    n_folds: int = N_FOLDS,
) -> tuple[Bundle, OOFPredictions]:
    edge_list = list(edge)
    labels_list = list(labels)
    oof = cross_validate(features, edge_list, labels_list, groups, seed=seed, n_folds=n_folds)

    cal_related, cal_labels, cal_direction = _fit_final_calibrators(oof, edge_list, labels_list)

    is_parent = np.array([e == "PARENT_OF" for e in edge_list])
    threshold = choose_threshold(oof.cal_direction[is_parent])

    features_arr = np.asarray(features, dtype=np.float64)
    relation = RelationModel(seed=seed).fit(features_arr, edge_list, labels_list)
    direction = DirectionModel(seed=seed).fit(
        features_arr[is_parent], [True] * int(is_parent.sum())
    )

    bundle = Bundle(
        relation=relation,
        direction=direction,
        cal_related=cal_related,
        cal_labels=cal_labels,
        cal_direction=cal_direction,
        threshold=threshold,
        feature_names=tuple(FEATURE_NAMES),
        seed=seed,
        code_sha=code_sha,
    )
    return bundle, oof


@dataclass(frozen=True)
class Prediction:
    p_edge: np.ndarray
    p_related: np.ndarray
    p_labels: np.ndarray
    p_direction: np.ndarray
    direction: list[str]


def predict(bundle: Bundle, features: np.ndarray) -> Prediction:
    if bundle.feature_names != tuple(FEATURE_NAMES):
        raise ValueError(
            "bundle.feature_names does not match today's FEATURE_NAMES: "
            f"bundle has {len(bundle.feature_names)} names, "
            f"today has {len(FEATURE_NAMES)}"
        )

    features_arr = np.asarray(features, dtype=np.float64)
    raw = bundle.relation.predict(features_arr)
    p_related = bundle.cal_related.transform(raw.p_related)

    p_labels = np.empty_like(raw.p_labels)
    for j, label_cal in enumerate(bundle.cal_labels):
        p_labels[:, j] = (
            raw.p_labels[:, j] if label_cal is None else label_cal.transform(raw.p_labels[:, j])
        )

    raw_direction = bundle.direction.predict(features_arr)
    p_direction = bundle.cal_direction.transform(raw_direction)
    direction = decide(p_direction, bundle.threshold)

    return Prediction(
        p_edge=raw.p_edge,
        p_related=p_related,
        p_labels=p_labels,
        p_direction=p_direction,
        direction=direction,
    )


def _sidecar_path(path: Path) -> Path:
    return path.parent / f"{path.name}.json"


def save(bundle: Bundle, path: Path) -> None:
    path = Path(path)
    sidecar = {
        "bundle_version": BUNDLE_VERSION,
        "feature_names": list(bundle.feature_names),
        "seed": bundle.seed,
        "code_sha": bundle.code_sha,
        "threshold": bundle.threshold,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgboost.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    with path.open("wb") as f:
        pickle.dump(bundle, f)
    _sidecar_path(path).write_text(json.dumps(sidecar))


def load(path: Path) -> Bundle:
    """Load a bundle saved by ``save``.

    Unpickling runs arbitrary code, so only ever call this on a file this
    project's own ``save`` produced, never on one from an untrusted source.
    """
    path = Path(path)
    sidecar_path = _sidecar_path(path)
    if not sidecar_path.exists():
        raise FileNotFoundError(f"sidecar not found: {sidecar_path}")

    sidecar = json.loads(sidecar_path.read_text())
    if sidecar.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(
            f"bundle_version {sidecar.get('bundle_version')!r} "
            f"does not match the current version {BUNDLE_VERSION}"
        )
    if sidecar.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("sidecar feature_names do not match today's FEATURE_NAMES")

    with path.open("rb") as f:
        bundle = pickle.load(f)

    if not isinstance(bundle, Bundle):
        raise ValueError(  # noqa: TRY004 - contract requires ValueError here
            f"unpickled object is not a Bundle, got {type(bundle)!r}"
        )
    if list(bundle.feature_names) != sidecar["feature_names"]:
        raise ValueError("unpickled bundle's feature_names do not match the sidecar")
    return bundle
