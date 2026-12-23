"""Tests for the metric helpers in eval/phase4_validation.py."""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.recipes import PairRecipe
from tests.owner import import_owner_module
from tests.unit.test_phase3_corpus import ref

for _m in ("relation", "direction", "calibrate", "train"):
    import_owner_module(f"datasetdna.models.{_m}")
from eval import phase4_validation as pv  # noqa: E402  (needs the owner modules above)


def test_binary_metrics_by_hand() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    m = pv.binary_metrics(y, p)
    assert m["n"] == 4 and m["positives"] == 2
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["auc"] == 0.75
    assert m["brier"] == pytest.approx(round((0.01 + 0.36 + 0.36 + 0.01) / 4, 4))


def test_binary_metrics_without_positives_is_undefined_not_zero() -> None:
    m = pv.binary_metrics(np.zeros(3, dtype=int), np.array([0.1, 0.2, 0.3]))
    assert m["recall"] is None and m["f1"] is None and m["auc"] is None


def test_fold_spread_skips_undefined_folds() -> None:
    y = np.array([1, 0, 0, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.2, 0.3, 0.8, 0.4])
    fold = np.array([0, 0, 1, 1, 2, 2])
    s = pv.fold_spread(y, p, fold, ["recall"])
    assert s["recall"] == {"mean": 1.0, "std": 0.0, "n_folds": 2}


def test_targets_met_or_not() -> None:
    m = {
        "related": {"calibrated": {"f1": 0.9, "auc": 0.85, "ece": 0.04}},
        "direction": {"all_parent_pairs": {"accuracy_on_decided": 0.81, "abstain_rate": 0.25}},
        "false_friends": {"share_predicted_related": None},
    }
    t = pv.targets(m)
    assert t["related_f1"]["met"] is True
    assert t["related_auc"]["met"] is False
    assert t["related_ece"]["met"] is True
    assert t["direction_accuracy"]["met"] is True
    assert t["direction_abstain"]["met"] is False
    assert t["false_friend_related"]["met"] is None


def test_shuffle_only_copies() -> None:
    parent = ref()

    def pair(pid: str, steps: list[tuple[str, dict[str, object]]], labels: list[str]) -> PairRecipe:
        return PairRecipe(
            pair_id=pid,
            kind="parent_child",
            edge="PARENT_OF",
            a=parent,
            b=ref(*steps),
            family_ids=[],
            labels=labels,
        )

    pairs = [
        pair("p1", [("shuffle", {})], ["EXACT_COPY"]),
        pair("p2", [("add_id_column", {})], ["EXACT_COPY"]),
        pair("p3", [("sample_rows", {"frac": 0.5})], ["ROW_SUBSET"]),
    ]
    assert pv.shuffle_only_copies(pairs).tolist() == [True, False, False]


def test_direction_confidence_by_hand() -> None:
    d = pv.direction_confidence(np.array([0.9, 0.2, 0.5, 0.7]))
    # 0.5 is left out; confidences 0.9, 0.8, 0.7; right, wrong, right.
    assert d["n"] == 3
    assert d["mean_confidence"] == 0.8 and d["share_right"] == round(2 / 3, 4)
    assert d["brier"] == round((0.01 + 0.64 + 0.09) / 3, 4)
