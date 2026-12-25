"""The fresh-clone reproducer's comparison rules. No network, no stages run."""

from __future__ import annotations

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
