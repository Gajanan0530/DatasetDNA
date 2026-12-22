"""Learn a pair's edge type (PARENT_OF / SIBLING / UNRELATED) and, for a
parent-child pair, which transform labels apply.

Contract: docs/contracts/relation.md (v1.0).

Design choices (D-041):
1. One 3-class edge-type model, plus eight yes/no label models trained only
   on PARENT_OF rows: "related" is defined as ``1 - P(UNRELATED)``, so the
   two can never contradict each other, and the label models only ever have
   to answer "given this is a parent-child pair, which changes were made?".
2. Both orientations, averaged: every training row is used as given and
   swapped (loop 8's ``ab_*``/``ba_*`` blocks trade places and every
   ``diff_*`` flips sign; see ``swap_features``), with the same targets
   either way. Prediction scores both orientations and averages them, so
   which table a caller happens to pass as ``a`` never changes the answer.
3. No class weights: probabilities stay honest and uncalibrated; loop 11
   fine-tunes them instead of undoing a training-time skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from xgboost.sklearn import XGBClassifier

from datasetdna.features.pair_features import FEATURE_NAMES

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

EDGE_TYPES: tuple[str, ...] = ("PARENT_OF", "SIBLING", "UNRELATED")
LABELS: tuple[str, ...] = (
    "EXACT_COPY",
    "ROW_SUBSET",
    "COLUMN_SUBSET",
    "MERGE",
    "RECODE",
    "NUMERIC_TRANSFORM",
    "TARGET_CHANGE",
    "NOISE",
)
XGB_PARAMS: Mapping[str, object] = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "n_jobs": 1,
}

_WIDTH = len(FEATURE_NAMES)
_NAME_INDEX: Mapping[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _build_swap_plan() -> tuple[np.ndarray, np.ndarray]:
    perm = np.empty(_WIDTH, dtype=np.intp)
    sign = np.ones(_WIDTH, dtype=np.float64)
    for j, name in enumerate(FEATURE_NAMES):
        if name.startswith("ab_"):
            perm[j] = _NAME_INDEX["ba_" + name[3:]]
        elif name.startswith("ba_"):
            perm[j] = _NAME_INDEX["ab_" + name[3:]]
        elif name.startswith("diff_"):
            perm[j] = j
            sign[j] = -1.0
        else:
            perm[j] = j
    return perm, sign


_SWAP_PERM, _SWAP_SIGN = _build_swap_plan()


def swap_features(features: np.ndarray) -> np.ndarray:
    """The feature row(s) as they would read with the two tables swapped."""
    _check_shape(features)
    out = features[:, _SWAP_PERM].astype(np.float64, copy=True)
    out *= _SWAP_SIGN
    return out


def _check_shape(features: np.ndarray) -> None:
    if features.ndim != 2 or features.shape[1] != _WIDTH:
        raise ValueError(
            f"features must have shape (n, {_WIDTH}), got {features.shape!r}"
        )


@dataclass(frozen=True)
class RelationOutput:
    p_edge: np.ndarray
    p_related: np.ndarray
    p_labels: np.ndarray


def _edge_classifier(seed: int) -> XGBClassifier:
    return XGBClassifier(
        **XGB_PARAMS, random_state=seed, objective="multi:softprob", num_class=3
    )


def _label_classifier(seed: int) -> XGBClassifier:
    return XGBClassifier(**XGB_PARAMS, random_state=seed, objective="binary:logistic")


def _proba64(model: XGBClassifier, features: np.ndarray) -> np.ndarray:
    """``predict_proba``, as float64: XGBoost returns float32, and every probability
    here (edge, related, labels) should share one dtype before loop 11 calibrates them.
    """
    proba: np.ndarray = model.predict_proba(features)
    return proba.astype(np.float64, copy=False)


class RelationModel:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.feature_names: tuple[str, ...] | None = None
        self._edge_model: XGBClassifier | None = None
        self._label_models: dict[str, XGBClassifier | float] = {}

    def fit(
        self,
        features: np.ndarray,
        edge: Sequence[str],
        labels: Sequence[Collection[str]],
    ) -> RelationModel:
        _check_shape(features)
        n = features.shape[0]
        if n == 0:
            raise ValueError("features must have at least one row")
        if len(edge) != n:
            raise ValueError(f"len(edge) ({len(edge)}) must equal n ({n})")
        if len(labels) != n:
            raise ValueError(f"len(labels) ({len(labels)}) must equal n ({n})")

        edge_set = set(EDGE_TYPES)
        label_set = set(LABELS)
        for e in edge:
            if e not in edge_set:
                raise ValueError(f"unknown edge type {e!r}")
        for e, labs in zip(edge, labels, strict=True):
            for lab in labs:
                if lab not in label_set:
                    raise ValueError(f"unknown label {lab!r}")
            if e != "PARENT_OF" and labs:
                raise ValueError(f"non-PARENT_OF row ({e!r}) has labels {set(labs)!r}")
        missing = edge_set - set(edge)
        if missing:
            raise ValueError(f"edge type(s) missing from training data: {missing!r}")

        features_arr = np.asarray(features, dtype=np.float64)
        swapped = swap_features(features_arr)

        y_edge = np.array([EDGE_TYPES.index(e) for e in edge] * 2)
        x_edge = np.vstack([features_arr, swapped])
        edge_model = _edge_classifier(self.seed)
        edge_model.fit(x_edge, y_edge)

        parent_idx = [i for i, e in enumerate(edge) if e == "PARENT_OF"]
        label_models: dict[str, XGBClassifier | float] = {}
        for label in LABELS:
            if not parent_idx:
                label_models[label] = 0.0
                continue
            y_label = np.array(
                [1 if label in labels[i] else 0 for i in parent_idx], dtype=np.intp
            )
            if y_label.min() == y_label.max():
                label_models[label] = float(y_label.mean())
                continue
            x_label = np.vstack([features_arr[parent_idx], swapped[parent_idx]])
            y_label_full = np.concatenate([y_label, y_label])
            clf = _label_classifier(self.seed)
            clf.fit(x_label, y_label_full)
            label_models[label] = clf

        self._edge_model = edge_model
        self._label_models = label_models
        self.feature_names = tuple(FEATURE_NAMES)
        return self

    def predict(self, features: np.ndarray) -> RelationOutput:
        if self._edge_model is None or self.feature_names is None:
            raise RuntimeError("RelationModel is not fitted")
        _check_shape(features)
        n = features.shape[0]
        if n == 0:
            return RelationOutput(
                p_edge=np.zeros((0, 3)),
                p_related=np.zeros((0,)),
                p_labels=np.zeros((0, len(LABELS))),
            )

        features_arr = np.asarray(features, dtype=np.float64)
        swapped = swap_features(features_arr)

        p_edge = (
            _proba64(self._edge_model, features_arr)
            + _proba64(self._edge_model, swapped)
        ) / 2
        p_related = 1.0 - p_edge[:, 2]

        p_labels = np.empty((n, len(LABELS)), dtype=np.float64)
        for j, label in enumerate(LABELS):
            model_or_const = self._label_models[label]
            if isinstance(model_or_const, float):
                p_labels[:, j] = model_or_const
            else:
                p_a = _proba64(model_or_const, features_arr)[:, 1]
                p_b = _proba64(model_or_const, swapped)[:, 1]
                p_labels[:, j] = (p_a + p_b) / 2

        return RelationOutput(p_edge=p_edge, p_related=p_related, p_labels=p_labels)
