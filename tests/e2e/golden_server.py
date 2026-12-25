"""The golden example behind the UI, for the owner's screenshots (not run on CI).

Builds the Phase 9 golden index without B (A, D and E), scored by the frozen Phase 4
bundle, writes B as a CSV for the upload, and serves the built UI. Needs the bundle.

    python -m tests.e2e.golden_server --port 8770
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from datasetdna.api.app import ApiConfig, create_app
from datasetdna.cli import frozen_scorer
from datasetdna.models import train as tr
from eval import phase5_test_run as tr5
from tests.golden.generate import build_golden
from tests.golden.test_golden_phase9 import SETTINGS, make_index

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args(argv)
    golden = build_golden()
    scorer = frozen_scorer()  # checks the bundle hash (D-048)
    work = Path(tempfile.mkdtemp(prefix="datasetdna-golden-ui-"))
    make_index(work / "index", ["A", "D", "E"], golden, tr.load(tr5.bundle_path()))
    out = ROOT / "web" / "e2e" / ".tmp"
    out.mkdir(parents=True, exist_ok=True)
    golden.tables["B"].to_csv(out / "golden_B.csv", index=False)  # synthetic golden table
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=work / "index",
            scorer=scorer,
            settings=SETTINGS,
            tmp_root=work / "uploads",
            feedback_path=work / "feedback.sqlite",
            web_dist=ROOT / "web" / "dist",
        )
    )
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
