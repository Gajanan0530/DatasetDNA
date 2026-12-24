"""`make eval`: rerun the evaluation and check it reproduces every committed result.

Each step runs as its own process with `DATASETDNA_RESULTS_DIR` pointed at a scratch
folder, so nothing under `results/` is touched. Then every result file is compared
with the committed one (the `provenance` stamp aside), and every figure byte for
byte. The single test run is never scored again: its own `--rerun-identical` mode
re-checks it against the committed file, and the committed file is what the later
steps read.

Needs the local caches the earlier phases built (base tables, sketches, feature
rows, the frozen bundle); rebuilding those from nothing is `make reproduce` (Phase 11).
The Phase 6 steps need their own caches (the real-family sketch store and feature
rows, the UCI bundle); without them those steps are skipped and the run says so.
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
HAND_CHECK_MD = REPO_ROOT / "docs" / "HAND_CHECK.md"
DOCS = (GALLERY, HAND_CHECK_MD)  # written by steps; the check restores them
WRITTEN = ("phase4_validation", "phase5_simclone_cv", "phase5_error_analysis")
COPIED = ("phase5_test",)  # read by later steps, never re-scored
STEPS: tuple[tuple[str, ...], ...] = (
    ("eval.phase4_validation", "--no-wandb"),
    ("eval.phase5_simclone",),
    ("eval.phase5_test_run", "--rerun-identical"),
    ("eval.phase5_errors",),
    ("eval.phase5_figures",),
)
# The steps that need the Phase 6 caches. Phase 7's graph report reads the verdicts the
# first step writes (and fetches OpenML upload dates once if they are not cached).
PHASE6_WRITTEN = (
    "phase6_real_families",
    "phase6_hand_check",
    "phase6_cross_hub",
    "phase7_graph_real_families",
)
PHASE6_STEPS: tuple[tuple[str, ...], ...] = (
    ("eval.phase6_real_families",),
    ("eval.phase6_hand_check",),
    ("eval.phase6_cross_hub", "score"),
    ("eval.phase7_graph_real_families",),
)


def payload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))["result"]


def differences(
    out: Path, committed: Path = RESULTS, written: Sequence[str] = WRITTEN
) -> list[str]:
    """Names of results and figures in ``out`` that differ from ``committed``."""
    bad = [n for n in written if payload(out / f"{n}.json") != payload(committed / f"{n}.json")]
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


def missing_phase6_caches() -> list[str]:
    """The local caches the Phase 6 steps need, if any are absent."""
    from eval import phase6_cross_hub as ch
    from eval import phase6_real_families as p6
    from eval import phase6_sketch as s6

    need = {
        "real-family sketch store": s6.store_path(),
        "real-family feature rows": p6.features_path(),
        "UCI bundle": ch.bundle_path(),
        "UCI training summary": ch.work_dir() / "train_info.json",
    }
    return [name for name, path in need.items() if not path.exists()]


REFERENCE_PLATFORM = "linux"  # the committed figures were drawn here; see D-061


def figures_comparable(platform: str = sys.platform) -> bool:
    """Font rasterizing differs by OS, so figure bytes are compared only on Linux (D-061)."""
    return platform.startswith(REFERENCE_PLATFORM)


def run_figures_only(out: Path) -> list[str]:
    """Without data: redraw the figures from the committed JSON and compare them.

    Off Linux the figures are drawn (which checks they render from the committed JSON)
    but not compared: the same matplotlib draws text a pixel apart there (D-061).
    """
    env = {**os.environ, "DATASETDNA_RESULTS_DIR": str(out)}
    for name in (*WRITTEN, *COPIED):
        shutil.copy2(RESULTS / f"{name}.json", out / f"{name}.json")
    print("==> eval.phase5_figures", flush=True)
    subprocess.run(
        [sys.executable, "-m", "eval.phase5_figures"], check=True, env=env, cwd=REPO_ROOT
    )
    figs = sorted((RESULTS / "figures").glob("*.png"))
    missing = [f"figures/{f.name}" for f in figs if not (out / "figures" / f.name).exists()]
    if not figures_comparable():
        print(f"drawn on {sys.platform}; figure bytes are compared only on Linux (D-061)")
        return missing
    return [
        f"figures/{f.name}"
        for f in figs
        if not (out / "figures" / f.name).exists()
        or (out / "figures" / f.name).read_bytes() != f.read_bytes()
    ]


def run_steps(out: Path, steps: Sequence[tuple[str, ...]] = STEPS) -> None:
    env = {**os.environ, "DATASETDNA_RESULTS_DIR": str(out)}
    for name in COPIED:
        shutil.copy2(RESULTS / f"{name}.json", out / f"{name}.json")
    for step in steps:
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
        what = "every figure" if figures_comparable() else "every figure drawn (not compared)"
        print(f"reproduced: {what} (results not rechecked: they need the caches)")
        return
    absent6 = missing_phase6_caches()
    if absent6:
        print("Phase 6 caches missing: " + ", ".join(absent6) + "; skipping the Phase 6 steps")
    steps = STEPS if absent6 else (*STEPS, *PHASE6_STEPS)
    written = WRITTEN if absent6 else (*WRITTEN, *PHASE6_WRITTEN)
    before = {doc: doc.read_bytes() for doc in DOCS}
    with tempfile.TemporaryDirectory() as tmp:
        out = args.keep or Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        try:
            run_steps(out, steps)
            after = {doc: doc.read_bytes() for doc in DOCS}
        finally:
            for doc, data in before.items():
                doc.write_bytes(data)  # the check never edits docs
        bad = differences(out, written=written)
        bad += [str(d.relative_to(REPO_ROOT)) for d in DOCS if after[d] != before[d]]
    if bad:
        raise SystemExit("not reproduced: " + ", ".join(bad))
    print(f"reproduced: {len(written)} result files, the test run and every figure")


if __name__ == "__main__":
    main()
