"""`make eval`: rerun the evaluation and check it reproduces every committed result.

Each step runs as its own process with `DATASETDNA_RESULTS_DIR` pointed at a scratch
folder, so nothing under `results/` is touched. Then every result file is compared
with the committed one (the `provenance` stamp aside), and every figure byte for
byte. The single test run is never scored again: its own `--rerun-identical` mode
re-checks it against the committed file, and the committed file is what the later
steps read.

Needs the local caches the earlier phases built (base tables, sketches, feature
rows, the frozen bundle); rebuilding those from nothing is `make reproduce` (Phase 11).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.config import REPO_ROOT

RESULTS = REPO_ROOT / "results"
GALLERY = REPO_ROOT / "docs" / "FAILURE_GALLERY.md"
WRITTEN = ("phase4_validation", "phase5_simclone_cv", "phase5_error_analysis")
COPIED = ("phase5_test",)  # read by later steps, never re-scored
STEPS: tuple[tuple[str, ...], ...] = (
    ("eval.phase4_validation", "--no-wandb"),
    ("eval.phase5_simclone",),
    ("eval.phase5_test_run", "--rerun-identical"),
    ("eval.phase5_errors",),
    ("eval.phase5_figures",),
)


def payload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))["result"]


def differences(out: Path, committed: Path = RESULTS) -> list[str]:
    """Names of results and figures in ``out`` that differ from ``committed``."""
    bad = [n for n in WRITTEN if payload(out / f"{n}.json") != payload(committed / f"{n}.json")]
    for fig in sorted((committed / "figures").glob("*.png")):
        new = out / "figures" / fig.name
        if not new.exists() or new.read_bytes() != fig.read_bytes():
            bad.append(f"figures/{fig.name}")
    return bad


def missing_caches() -> list[str]:
    """The local caches the data steps need, if any are absent."""
    from eval import phase4_features as f4
    from eval import phase5_test_run as tr5

    need = {
        "train+val feature rows": f4.cache_dir() / "rows.jsonl",
        "SimClone feature rows": REPO_ROOT / "data" / "cache" / "experiments" / "simclone",
        "frozen bundle": tr5.bundle_path(),
        "test-run predictions": tr5.predictions_path(),
    }
    return [name for name, path in need.items() if not path.exists()]


def run_figures_only(out: Path) -> list[str]:
    """Without data: redraw the figures from the committed JSON and compare them."""
    env = {**os.environ, "DATASETDNA_RESULTS_DIR": str(out)}
    for name in (*WRITTEN, *COPIED):
        shutil.copy2(RESULTS / f"{name}.json", out / f"{name}.json")
    print("==> eval.phase5_figures", flush=True)
    subprocess.run(
        [sys.executable, "-m", "eval.phase5_figures"], check=True, env=env, cwd=REPO_ROOT
    )
    bad = []
    for fig in sorted((RESULTS / "figures").glob("*.png")):
        new = out / "figures" / fig.name
        if not new.exists() or new.read_bytes() != fig.read_bytes():
            bad.append(f"figures/{fig.name}")
    return bad


def run_steps(out: Path) -> None:
    env = {**os.environ, "DATASETDNA_RESULTS_DIR": str(out)}
    for name in COPIED:
        shutil.copy2(RESULTS / f"{name}.json", out / f"{name}.json")
    for step in STEPS:
        # The re-check compares against the committed file, so it reads results/.
        step_env = os.environ.copy() if step[0] == "eval.phase5_test_run" else env
        print("==>", " ".join(step), flush=True)
        subprocess.run([sys.executable, "-m", *step], check=True, env=step_env, cwd=REPO_ROOT)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--keep", type=Path, default=None, help="keep the outputs here")
    args = parser.parse_args(argv)
    absent = missing_caches()
    if absent:
        print("local caches missing: " + ", ".join(absent))
        print("checking only what needs no data: the figures, from the committed JSON")
        with tempfile.TemporaryDirectory() as tmp:
            bad = run_figures_only(args.keep or Path(tmp))
        if bad:
            raise SystemExit("not reproduced: " + ", ".join(bad))
        print("reproduced: every figure (results not rechecked: they need the caches)")
        return
    gallery_before = GALLERY.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        out = args.keep or Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        try:
            run_steps(out)
            gallery_after = GALLERY.read_bytes()
        finally:
            GALLERY.write_bytes(gallery_before)  # the check never edits docs
        bad = differences(out)
        if gallery_after != gallery_before:
            bad.append("docs/FAILURE_GALLERY.md")
    if bad:
        raise SystemExit("not reproduced: " + ", ".join(bad))
    print(f"reproduced: {len(WRITTEN)} result files, the test run and every figure")


if __name__ == "__main__":
    main()
