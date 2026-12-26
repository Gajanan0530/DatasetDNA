"""The fresh-clone reproducer's comparison rules. No network, no stages run."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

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


def test_a_bundle_is_matched_only_by_its_commit_stamp() -> None:
    import hashlib

    built, old = "a" * 40, "b" * 40
    frozen = b"weights" + old.encode() + b"tail"
    rebuilt = b"weights" + built.encode() + b"tail"
    want = hashlib.sha256(frozen).hexdigest()
    assert ra.restamped_sha(rebuilt, built, ["c" * 40, old], want) == old
    assert ra.restamped_sha(rebuilt, built, ["c" * 40], want) is None  # no commit fits
    changed = b"WEIGHTS" + built.encode() + b"tail"  # a real difference is never excused
    assert ra.restamped_sha(changed, built, [old], want) is None
    twice = rebuilt + built.encode()  # an ambiguous stamp is refused
    assert ra.restamped_sha(twice, built, [old], want) is None


def test_only_proved_bundle_hashes_are_excused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    committed = {"result": {"bundle": {"sha256": "old"}, "n": 1}}
    monkeypatch.setattr(ra, "committed", lambda p: json.dumps(committed).encode())
    new = tmp_path / "r.json"
    new.write_text(json.dumps({"result": {"bundle": {"sha256": "new"}, "n": 1}}))
    out = ra.compare_json("results/x.json", new, {"new": "old"})
    assert out["status"] == "identical_apart_from_code_sha"
    assert out["differs_at"] == ["bundle.sha256"]
    assert ra.compare_json("results/x.json", new, {})["status"] == "differs"
    new.write_text(json.dumps({"result": {"bundle": {"sha256": "new"}, "n": 2}}))
    assert ra.compare_json("results/x.json", new, {"new": "old"})["status"] == "differs"


def test_phase3_trims_only_keys_the_left_out_base_alone_sketched() -> None:
    from types import SimpleNamespace

    def pair(base: str, a: str, b: str, edge: str = "PARENT_OF") -> SimpleNamespace:
        a_ref = SimpleNamespace(base_id=base, key=lambda: a)
        return SimpleNamespace(a=a_ref, b=SimpleNamespace(key=lambda: b), edge=edge)

    groups = [
        [pair("x", "x0", "x1"), pair("x", "x0", "y0", "UNRELATED")],
        [pair("y", "y0", "y1")],
    ]
    got = ra.phase3_keys_only_in("x", groups, ":h")
    assert got == {"x0", "x1", "x1:h"}  # y0 is also sketched by y's own group
    with pytest.raises(SystemExit):
        ra.phase3_keys_only_in("z", groups, ":h")


def _committed_json(monkeypatch: pytest.MonkeyPatch, result: Mapping[str, object]) -> None:
    import json

    monkeypatch.setattr(ra, "committed", lambda p: json.dumps({"result": result}).encode())


def _rebuilt(tmp_path: Path, result: Mapping[str, object]) -> Path:
    import json

    new = tmp_path / "r.json"
    new.write_text(json.dumps({"result": result}), encoding="utf-8")
    return new


def test_a_field_added_by_later_reporting_code_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = "results/phase1_fetch_all.json"
    _committed_json(monkeypatch, {"n": 2})
    new = _rebuilt(tmp_path, {"n": 2, "incomplete_parquet": ["a"]})
    out = ra.compare_json(path, new)
    assert out["status"] == "identical_apart_from_later_reporting"
    assert out["reporting_changed_in"] == ra.LATER_REPORTING[path]["commit"]
    # Only for the file it was added to, and never with another difference.
    assert ra.compare_json("results/other.json", new)["status"] == "differs"
    new = _rebuilt(tmp_path, {"n": 3, "incomplete_parquet": ["a"]})
    assert ra.compare_json(path, new)["status"] == "differs"


def test_a_longer_skip_reason_must_start_with_the_committed_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = "results/benchmark_v2_stats.json"
    _committed_json(monkeypatch, {"skipped_bases": {"b": "load failed: ArrowInvalid"}})
    longer = {"skipped_bases": {"b": "load failed: ArrowInvalid: could not open"}}
    out = ra.compare_json(path, _rebuilt(tmp_path, longer))
    assert out["status"] == "identical_apart_from_later_reporting"
    other = {"skipped_bases": {"b": "load failed: KeyError: x"}}
    assert ra.compare_json(path, _rebuilt(tmp_path, other))["status"] == "differs"
    extra = {"skipped_bases": {"b": "load failed: ArrowInvalid", "c": "load failed"}}
    assert ra.compare_json(path, _rebuilt(tmp_path, extra))["status"] == "differs"


def test_the_test_result_counts_only_if_its_rerun_check_passed() -> None:
    path = "results/phase5_test.json"
    assert ra.rerun_checked(path, {ra.RERUN_CHECKED[path]})["status"] == "identical_by_rerun_check"
    assert ra.rerun_checked(path, set())["status"] == "not_written"


def test_placeholder_files_are_not_results() -> None:
    assert ra.is_placeholder("results/.gitkeep")
    assert not ra.is_placeholder("results/phase2_golden.json")


def test_compare_only_reads_the_finished_steps_back(tmp_path: Path) -> None:
    import json

    (tmp_path / "phase5.2.done").write_text(json.dumps({"command": "a --rerun-identical"}))
    (tmp_path / "started").write_text("1.0")
    assert ra.logged_steps(tmp_path) == [{"command": "a --rerun-identical"}]


def test_logged_commands_hold_no_machine_path() -> None:
    root = Path("/home/someone/clone")
    # Joined with Path, as the stages do, so the separator is the platform's own.
    cmd = f"benchmark.build_benchmark --manifest-root {root / 'data' / 'cache' / 'm'} --registry x"
    rel = Path("data", "cache", "m")
    assert ra.portable(cmd, root) == f"benchmark.build_benchmark --manifest-root {rel} --registry x"
    assert ra.portable(f"x --dir {root}", root) == "x --dir ."
