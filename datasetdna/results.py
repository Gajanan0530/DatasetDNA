"""Write result files under ``results/``, stamped so every number traces to a commit.

Every number in the README or docs must come from a file written here (spec: non-negotiable 1).
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datasetdna.config import REPO_ROOT, load_settings


def git_state(cwd: Path = REPO_ROOT) -> dict[str, Any]:
    """Return the current commit SHA and whether the working tree has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        # Untracked files count as dirty (an uncommitted script may have produced the result),
        # except outputs under results/ and the gitignored data/ cache.
        porcelain = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        dirty = any(not line[3:].startswith("results/") for line in porcelain if line.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": None, "git_dirty": None}
    return {"git_sha": sha, "git_dirty": dirty}


def stamp(seed: int | None = None) -> dict[str, Any]:
    """Provenance block added to every result file."""
    return {
        **git_state(),
        "seed": load_settings().seed if seed is None else seed,
        "created_utc": datetime.now(tz=UTC).replace(microsecond=0).isoformat(),
    }


def write_result(
    name: str,
    payload: dict[str, Any],
    *,
    seed: int | None = None,
    results_dir: Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Write ``results/<name>.json`` with a provenance stamp. Returns the path written.

    Pass ``provenance=stamp()`` taken at the START of a run when the run writes other
    files first, so the stamp describes the code that ran, not the run's own outputs.
    """
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"invalid result name: {name!r}")
    out_dir = results_dir or load_settings().results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    body = {"provenance": provenance or stamp(seed), "result": payload}
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
