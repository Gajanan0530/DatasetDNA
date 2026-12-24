"""Builder Mode guardrails: OWNERSHIP.md and .claude/settings.json must agree,
and no OWNER file may be committed by the assistant's git identity."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OWNERSHIP = ROOT / "docs" / "OWNERSHIP.md"
SETTINGS = ROOT / ".claude" / "settings.json"
ASSISTANT_EMAILS = {"noreply@anthropic.com"}

_ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*OWNER\s*\|")
_RULE = re.compile(r"^Edit\(/(.+)\)$")


def owner_paths() -> set[str]:
    rows = OWNERSHIP.read_text(encoding="utf-8").splitlines()
    return {m.group(1) for line in rows if (m := _ROW.match(line))}


def denied_paths() -> set[str]:
    deny = json.loads(SETTINGS.read_text(encoding="utf-8"))["permissions"]["deny"]
    out = set()
    for rule in deny:
        m = _RULE.match(rule)
        if m:
            out.add(m.group(1))
    return out


def test_owner_table_is_not_empty() -> None:
    assert len(owner_paths()) == 19


def test_every_owner_path_has_a_deny_rule() -> None:
    missing = owner_paths() - denied_paths()
    assert not missing, f"OWNER paths without a deny rule: {sorted(missing)}"


def test_every_deny_rule_is_an_owner_path() -> None:
    extra = denied_paths() - owner_paths()
    assert not extra, f"deny rules for paths not marked OWNER: {sorted(extra)}"


def test_owner_paths_are_python_files_in_known_packages() -> None:
    for p in owner_paths():
        assert p.endswith(".py")
        assert (ROOT / p).parent.is_dir(), f"package folder missing for {p}"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_no_owner_file_committed_by_assistant() -> None:
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if shallow.stdout.strip() == "true":
        # In a shallow clone the oldest fetched commit seems to add every file, so authorship
        # cannot be judged. CI fetches full history (fetch-depth: 0) to run this for real.
        pytest.fail("shallow clone: fetch full history (git fetch --unshallow) to run this check")
    for p in sorted(owner_paths()):
        res = subprocess.run(
            ["git", "log", "--format=%ae", "--", p],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            pytest.skip("not a git checkout with history")
        authors = set(res.stdout.split())
        assert not (authors & ASSISTANT_EMAILS), f"{p} was committed by the assistant"
