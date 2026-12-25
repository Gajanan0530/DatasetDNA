"""Branch coverage of the test suite, per package (Phase 11). `make test-cov`.

Reads the JSON report that `pytest --cov --cov-report=json:<path>` wrote and stores the
totals: line and branch counts, overall and per top-level package. No source is stored.
Each run is kept under a label, so one file holds both:

* ``local``: this machine, with its data caches (the cache-dependent tests run);
* ``no_caches``: an empty cache folder, as on CI. The CI floor is set from this one.

    uv run python -m eval.phase11_coverage <coverage.json> --label local
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.config import load_settings
from datasetdna.results import write_result

RESULT_NAME = "phase11_coverage"


def package_of(path: str) -> str:
    parts = Path(path).as_posix().split("/")
    return "/".join(parts[:2]) if parts[0] == "datasetdna" and len(parts) > 2 else parts[0]


def pct(covered: int, total: int) -> float:
    return round(100.0 * covered / total, 2) if total else 100.0


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    groups: dict[str, dict[str, int]] = {}
    for path, f in report["files"].items():
        s = f["summary"]
        g = groups.setdefault(
            package_of(path),
            dict.fromkeys(
                ("files", "statements", "covered_lines", "branches", "covered_branches"), 0
            ),
        )
        g["files"] += 1
        g["statements"] += s["num_statements"]
        g["covered_lines"] += s["covered_lines"]
        g["branches"] += s.get("num_branches", 0)
        g["covered_branches"] += s.get("covered_branches", 0)
    t = report["totals"]
    return {
        "total_percent": round(t["percent_covered"], 2),
        "line_percent": pct(t["covered_lines"], t["num_statements"]),
        "branch_percent": pct(t.get("covered_branches", 0), t.get("num_branches", 0)),
        "statements": t["num_statements"],
        "branches": t.get("num_branches", 0),
        "by_package": {
            k: {
                **v,
                "line_percent": pct(v["covered_lines"], v["statements"]),
                "branch_percent": pct(v["covered_branches"], v["branches"]),
            }
            for k, v in sorted(groups.items())
        },
        "platform": sys.platform,
        "python": sys.version.split()[0],
    }


def previous_runs() -> dict[str, Any]:
    path = load_settings().results_dir / f"{RESULT_NAME}.json"
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8"))["result"].get("runs", {}))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("report", type=Path)
    ap.add_argument("--label", default="local", choices=("local", "no_caches"))
    ap.add_argument("--exit-code", type=int, default=0, help="the pytest exit code, recorded")
    args = ap.parse_args(argv)
    out = summarize(json.loads(args.report.read_text(encoding="utf-8")))
    out["pytest_exit_code"] = args.exit_code
    runs = previous_runs()
    runs[args.label] = out
    print(write_result(RESULT_NAME, {"runs": runs}))
    print(
        f"total {out['total_percent']}% "
        f"(lines {out['line_percent']}%, branches {out['branch_percent']}%)"
    )


if __name__ == "__main__":
    main()
