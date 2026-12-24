"""Tests for the figures and the reproduction check (eval/phase5_figures.py, reproduce_eval.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval import phase5_figures as pf
from eval import reproduce_eval as rp

NEEDED = ("phase4_validation", "phase5_test", "phase5_error_analysis")


@pytest.fixture(scope="module")
def results() -> dict[str, dict[str, Any]]:
    if not all((rp.RESULTS / f"{n}.json").exists() for n in NEEDED):
        pytest.skip("committed result files are not present")
    return pf.load(rp.RESULTS)


def test_every_figure_draws_and_is_deterministic(
    results: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for f in pf.FIGURES:
        a = f(results, tmp_path / "a")
        b = f(results, tmp_path / "b")
        assert a.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert a.read_bytes() == b.read_bytes(), a.name


def _write(dir_: Path, name: str, result: object, sha: str) -> None:
    body = {"provenance": {"git_sha": sha}, "result": result}
    (dir_ / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")


def test_differences_ignores_provenance_and_catches_changes(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old, new):
        (d / "figures").mkdir(parents=True)
    for n in rp.WRITTEN:
        _write(old, n, {"x": 1}, "aaa")
        _write(new, n, {"x": 1}, "bbb")
    (old / "figures" / "f.png").write_bytes(b"png")
    (new / "figures" / "f.png").write_bytes(b"png")
    assert rp.differences(new, old) == []
    _write(new, rp.WRITTEN[0], {"x": 2}, "bbb")
    (new / "figures" / "f.png").write_bytes(b"other")
    assert rp.differences(new, old) == [rp.WRITTEN[0], "figures/f.png"]
    (new / "figures" / "f.png").unlink()
    assert "figures/f.png" in rp.differences(new, old)


def test_figures_are_compared_only_on_linux() -> None:
    assert rp.figures_comparable("linux")
    assert not rp.figures_comparable("win32")
    assert not rp.figures_comparable("darwin")
