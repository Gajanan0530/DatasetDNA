"""For a pair of tables, the chance that table ``a`` is the parent, plus a
small function to turn that chance into a decision with an abstain option.

Contract: docs/contracts/direction.md (v1.0).

Design choices (D-042):
1. Train both ways, average both ways: one binary classifier ``q`` is
   trained on every row as given (target: "a is parent") and swapped
   (target: "b is parent"), and the predicted chance is
   ``p = 0.5 + (q(f) - q(swap(f))) / 2``. Swapping the two tables then
   turns ``p`` into ``1 - p`` by construction (up to floating-point
   rounding), and a pair whose features don't change under the swap
   (identical tables) scores *exactly* 0.5, because ``q(f) - q(f)`` is
   exactly zero: content alone can't say which copy came first, so the
   model says so.
2. All PARENT_OF pairs (parent_child, grandparent, merge) train the model;
   the caller decides which rows that includes.
3. The abstain threshold is not stored in this module: ``decide`` takes it
   as an argument, so it can be chosen later, on calibrated chances
   (loop 11/12), rather than baked in here.

``XGB_PARAMS`` and ``swap_features`` are reused from ``relation.py`` (loop
9), not copied, so there is one source of truth for both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from xgboost.sklearn import XGBClassifier

from datasetdna.features.pair_features import FEATURE_NAMES
from datasetdna.models.relation import XGB_PARAMS, swap_features

if TYPE_CHECKING:
    from collections.abc import Sequence

DIRECTIONS: tuple[str, ...] = ("A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED")

_WIDTH = len(FEATURE_NAMES)


def _check_shape(features: np.ndarray) -> None:
    if features.ndim != 2 or features.shape[1] != _WIDTH:
        raise ValueError(f"features must have shape (n, {_WIDTH}), got {features.shape!r}")


class DirectionModel:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.feature_names: tuple[str, ...] | None = None
        self._model: XGBClassifier | None = None

    def fit(self, features: np.ndarray, a_is_parent: Sequence[bool]) -> DirectionModel:
        _check_shape(features)
        n = features.shape[0]
        if n == 0:
            raise ValueError("features must have at least one row")
        if len(a_is_parent) != n:
            raise ValueError(f"len(a_is_parent) ({len(a_is_parent)}) must equal n ({n})")

        features_arr = np.asarray(features, dtype=np.float64)
        swapped = swap_features(features_arr)

        y_given = np.array([1 if a else 0 for a in a_is_parent], dtype=np.intp)
        y = np.concatenate([y_given, 1 - y_given])
        x = np.vstack([features_arr, swapped])

        model = XGBClassifier(**XGB_PARAMS, random_state=self.seed, objective="binary:logistic")
        model.fit(x, y)

        self._model = model
        self.feature_names = tuple(FEATURE_NAMES)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._model is None or self.feature_names is None:
            raise RuntimeError("DirectionModel is not fitted")
        _check_shape(features)
        n = features.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        features_arr = np.asarray(features, dtype=np.float64)
        swapped = swap_features(features_arr)

        q_given: np.ndarray = self._model.predict_proba(features_arr)[:, 1].astype(np.float64)
        q_swapped: np.ndarray = self._model.predict_proba(swapped)[:, 1].astype(np.float64)
        p: np.ndarray = 0.5 + (q_given - q_swapped) / 2
        return p


def decide(p: np.ndarray, threshold: float) -> list[str]:
    if not (0.5 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.5, 1], got {threshold!r}")
    if p.ndim != 1:
        raise ValueError(f"p must be 1-D, got shape {p.shape!r}")
    if p.size and (np.isnan(p).any() or np.any(p < 0.0) or np.any(p > 1.0)):
        raise ValueError("p must hold only finite values in [0, 1]")

    out: list[str] = []
    for value in p:
        if value > 0.5 and value >= threshold:
            out.append("A_IS_PARENT")
        elif value < 0.5 and value <= 1.0 - threshold:
            out.append("B_IS_PARENT")
        else:
            out.append("UNDETERMINED")
    return out
