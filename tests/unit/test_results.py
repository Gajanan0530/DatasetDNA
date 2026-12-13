from __future__ import annotations

import json
from pathlib import Path

import pytest

from datasetdna.results import git_state, write_result


def test_write_result_is_stamped(tmp_path: Path) -> None:
    path = write_result("demo", {"n": 3}, seed=11, results_dir=tmp_path)
    body = json.loads(path.read_text())
    assert body["result"] == {"n": 3}
    prov = body["provenance"]
    assert prov["seed"] == 11
    assert set(prov) >= {"git_sha", "git_dirty", "created_utc"}


def test_git_state_in_repo() -> None:
    state = git_state()
    assert state["git_sha"] is None or len(state["git_sha"]) == 40


def test_git_state_outside_repo(tmp_path: Path) -> None:
    assert git_state(tmp_path)["git_sha"] is None


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden"])
def test_bad_names_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        write_result(bad, {}, results_dir=tmp_path)


def test_untracked_code_counts_as_dirty(tmp_path: Path) -> None:
    import subprocess

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    assert git_state(tmp_path)["git_dirty"] is False
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "r.json").write_text("{}")
    assert git_state(tmp_path)["git_dirty"] is False  # outputs do not count
    (tmp_path / "script.py").write_text("print(1)")
    assert git_state(tmp_path)["git_dirty"] is True  # uncommitted code does


def test_explicit_provenance_is_used(tmp_path: Path) -> None:
    prov = {"git_sha": "abc", "git_dirty": False, "seed": 1, "created_utc": "t"}
    path = write_result("p", {"x": 1}, results_dir=tmp_path, provenance=prov)
    assert json.loads(path.read_text())["provenance"] == prov
