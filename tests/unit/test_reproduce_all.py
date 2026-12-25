"""The fresh-clone reproducer's comparison rules. No network, no stages run."""

from __future__ import annotations

import pytest

from eval import reproduce_all as ra


def test_timing_fields_are_left_out_and_listed() -> None:
    dropped: list[str] = []
    out = ra.strip_volatile(
        {"seconds": 3.1, "n": 5, "inner": {"wall_seconds": 1, "x": [{"elapsed": 2, "y": 1}]}},
        dropped=dropped,
    )
    assert out == {"n": 5, "inner": {"x": [{"y": 1}]}}
    assert sorted(dropped) == ["inner.wall_seconds", "inner.x[].elapsed", "seconds"]


def test_seconds_as_a_whole_word_is_timing_wherever_it_sits() -> None:
    got = ra.strip_volatile(
        {"secondary": 1, "sketch_seconds_max": 3, "timing_seconds_per_pair": 2, "secondsish": 4}
    )
    assert got == {"secondary": 1, "secondsish": 4}


def test_diff_paths_name_where_results_differ() -> None:
    assert ra.diff_paths({"a": 1, "b": [1, 2]}, {"a": 1, "b": [1, 2]}) == []
    assert ra.diff_paths({"a": 1, "b": [1, 2]}, {"a": 2, "b": [1, 3]}) == ["a", "b[1]"]
    assert ra.diff_paths({"a": [1]}, {"a": [1, 2]}) == ["a (length 2 vs 1)"]
    assert ra.diff_paths({"a": 1}, {"b": 1}) == ["a", "b"]


def test_markdown_compares_without_its_stamp() -> None:
    a = b"<!-- provenance: git_sha=1 -->\n# Sheet\nrow\n"
    b = b"<!-- provenance: git_sha=2 -->\n# Sheet\nrow\n"
    assert ra.no_stamp(a) == ra.no_stamp(b)
    assert ra.no_stamp(a) != ra.no_stamp(b"# Sheet\nother\n")


def test_every_phase8_result_is_marked_not_reproduced() -> None:
    from pathlib import Path

    from datasetdna.config import REPO_ROOT

    phase8 = {f"results/{p.name}" for p in (REPO_ROOT / "results").glob("phase8_*.json")}
    assert phase8 and phase8 <= set(ra.NOT_REPRODUCED)
    assert all(Path(REPO_ROOT / p).exists() for p in ra.NOT_REPRODUCED)


def test_each_benchmark_is_rebuilt_from_the_registry_it_was_frozen_with() -> None:
    import hashlib
    import json

    from datasetdna.config import REPO_ROOT

    stage = next(s for s in ra.stages() if s.name == "benchmarks")
    for step in stage.steps:
        version = step[step.index("--version") + 1]
        reg = (
            step[step.index("--registry") + 1]
            if "--registry" in step
            else "benchmark/base_tables.yaml"
        )
        manifest = json.loads(
            (REPO_ROOT / "benchmark/manifests" / version / "manifest.json").read_text()
        )
        assert (
            hashlib.sha256((REPO_ROOT / reg).read_bytes()).hexdigest()
            == manifest["registry_sha256"]
        )
    assert set(ra.OWN_CODE) | {s[s.index("--version") + 1] for s in stage.steps} == set(
        ra.BENCHMARKS
    )


def test_a_known_hand_edit_is_reported_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    path = "results/phase1_spot_check_v2.md"
    committed = b"<!-- provenance: a -->\n# Phase 1 spot check: 30 benchmark pairs (v2)\nrow\n"
    monkeypatch.setattr(ra, "committed", lambda p: committed)
    rebuilt = b"<!-- provenance: b -->\n# Phase 1 spot check: 30 benchmark pairs\nrow\n"
    out = ra.compare_markdown(path, rebuilt)
    assert out["status"] == "identical_apart_from_known_edits"
    assert out["edits"] == ["# Phase 1 spot check: 30 benchmark pairs (v2)"]
    assert ra.compare_markdown(path, rebuilt + b"extra\n")["status"] == "differs"
    assert ra.compare_markdown("results/other.md", rebuilt)["status"] == "differs"
