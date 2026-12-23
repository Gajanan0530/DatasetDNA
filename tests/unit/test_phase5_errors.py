"""Tests for the error analysis helpers (eval/phase5_errors.py)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.owner import import_owner_module

for _m in ("models.train", "models.calibrate"):
    import_owner_module(f"datasetdna.{_m}")
import_owner_module("eval.metrics")
from eval import phase5_errors as pe  # noqa: E402


def test_size_bin_edges() -> None:
    assert pe.size_bin(0) == "under 1,000 rows"
    assert pe.size_bin(999.9) == "under 1,000 rows"
    assert pe.size_bin(1_000) == "1,000 to 10,000"
    assert pe.size_bin(10_000) == "over 10,000"


def test_group_errors_counts() -> None:
    keys = ["a", "a", "b", "b", "b"]
    related_wrong = np.array([True, False, False, False, True])
    edge_wrong = np.array([True, True, False, False, False])
    is_parent = np.array([True, True, True, False, False])
    dir_wrong = np.array([True, False, False, False, False])
    abstain = np.array([False, True, False, False, False])
    g = pe.group_errors(keys, related_wrong, edge_wrong, is_parent, dir_wrong, abstain)
    assert g["a"] == {
        "n": 2,
        "related_wrong": 1,
        "related_wrong_rate": 0.5,
        "edge_wrong": 2,
        "edge_wrong_rate": 1.0,
        "parent_pairs": 2,
        "direction_abstained": 1,
        "direction_wrong": 1,
        "direction_wrong_rate_on_decided": 1.0,
    }
    assert g["b"]["parent_pairs"] == 1 and g["b"]["direction_wrong_rate_on_decided"] == 0.0


def test_check_matches_result() -> None:
    y = np.array([True, True, False])
    p = np.array([0.9, 0.8, 0.1])
    pe.check_matches_result(y, p, {"model": {"related": {"f1": {"value": 1.0}}}})
    with pytest.raises(RuntimeError):
        pe.check_matches_result(y, p, {"model": {"related": {"f1": {"value": 0.5}}}})


def _group() -> dict[str, dict[str, object]]:
    return {
        "x": {
            "n": 1,
            "related_wrong": 0,
            "edge_wrong": 0,
            "parent_pairs": 0,
            "direction_abstained": 0,
            "direction_wrong": 0,
        }
    }


def test_gallery_markdown_renders_every_section() -> None:
    r = {
        "n_pairs": 1,
        "totals": {
            "related_wrong": 0,
            "edge_wrong": 0,
            "direction_wrong": 0,
            "direction_abstained": 0,
        },
        "by_kind": _group(),
        "by_step_to_b": _group(),
        "by_smaller_table_size": _group(),
        "labels_missed_on_parent_pairs": {"RECODE": 2},
        "most_confident_mistakes": {
            "wrong direction": [],
            "called related, but unrelated": [
                {
                    "pair_id": "p1",
                    "base": "openml:1",
                    "kind": "parent_child",
                    "true_edge": "PARENT_OF",
                    "steps_to_b": ["shuffle"],
                    "true_labels": [],
                    "evidence": "Related with confidence 90%.",
                }
            ],
        },
    }
    md = pe.gallery_markdown(r)
    for part in (
        "## By pair kind",
        "## By mutation step",
        "| RECODE | 2 |",
        "### Wrong direction",
        "None.",
        "**p1**",
        "> Related with confidence 90%.",
    ):
        assert part in md
