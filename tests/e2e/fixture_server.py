"""A server for the Playwright tests: a small index built from a fake hub, with a scripted
scorer, serving the built UI. No network, no model bundle, so it runs on CI.

The scripted verdicts give each UI state a real case:

* ``fake:root`` is the parent of ``fake:rows`` (row subset, 95%);
* ``fake:root`` is the parent of ``fake:cols`` (column subset, 55%: low confidence);
* ``fake:rows`` and ``fake:cols`` are then siblings by common parent;
* ``fake:loner`` matches nothing (the "no relatives" state).

Run from the repository root:
    python -m tests.e2e.fixture_server --port 8765 [--mode normal|empty|no-model]
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from datasetdna.api.app import ApiConfig, create_app
from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.schema import Edge
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import FakeHub
from tests.tables import make_table

ROOT = Path(__file__).resolve().parents[2]
CAPS = SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50)
Mode = Literal["normal", "empty", "no-model"]


def tables() -> dict[str, pd.DataFrame]:
    root = make_table(400, seed=1)
    return {
        "root": root,
        "rows": root.iloc[:250].reset_index(drop=True),
        "cols": root[["age", "income", "city", "label"]].copy(),
        "loner": make_table(300, seed=77).rename(columns=lambda c: f"x_{c}"),
    }


# (parent, child) -> (p_related, labels, evidence)
PARENTS: dict[tuple[str, str], tuple[float, tuple[Any, ...], tuple[str, ...]]] = {
    ("fake:root", "fake:rows"): (
        0.95,
        ("ROW_SUBSET",),
        ("the child has 0.62 times as many rows as the parent", "all 5 columns match exactly"),
    ),
    ("fake:root", "fake:cols"): (
        0.55,
        ("COLUMN_SUBSET",),
        ("the child keeps 4 of the parent's 5 columns", "row counts are equal"),
    ),
}


class ScriptedScorer:
    """Verdicts by table id; an upload is scored as a child of whatever it is compared to."""

    def __call__(self, sketches: Mapping[str, Any], pairs: Sequence[tuple[str, str]]) -> list[Edge]:
        out = []
        for a, b in pairs:
            if (a, b) in PARENTS or (b, a) in PARENTS:
                a_parent = (a, b) in PARENTS
                p, labels, ev = PARENTS[(a, b) if a_parent else (b, a)]
                out.append(
                    Edge(
                        a=a,
                        b=b,
                        p_related=p,
                        edge_type="PARENT_OF",
                        direction="A_IS_PARENT" if a_parent else "B_IS_PARENT",
                        p_direction=0.9 if a_parent else 0.1,
                        labels=labels,
                        evidence=ev,
                    )
                )
            elif a.startswith("upload:") or b.startswith("upload:"):
                a_parent = b.startswith("upload:")
                out.append(
                    Edge(
                        a=a,
                        b=b,
                        p_related=0.88,
                        edge_type="PARENT_OF",
                        direction="A_IS_PARENT" if a_parent else "B_IS_PARENT",
                        p_direction=0.85 if a_parent else 0.15,
                        labels=("ROW_SUBSET",),
                        evidence=("the upload's columns all match",),
                    )
                )
            else:
                out.append(
                    Edge(
                        a=a,
                        b=b,
                        p_related=0.04,
                        edge_type="UNRELATED",
                        direction="UNDETERMINED",
                        p_direction=0.5,
                    )
                )
        return out


def build(folder: Path, mode: Mode) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    hub = FakeHub({} if mode == "empty" else tables())
    with SketchStore(folder / "sketches.sqlite") as st, GraphStore(folder / "graph.sqlite") as g:
        Crawler(hub, FakeLedger(), st, g, Filters(CAPS), Settings(), ScriptedScorer()).run(
            CrawlConfig(hub="fake", limit=10, max_bytes=10**9)
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mode", choices=["normal", "empty", "no-model"], default="normal")
    ap.add_argument("--dist", type=Path, default=ROOT / "web" / "dist")
    args = ap.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="datasetdna-e2e-"))
    build(work / "index", args.mode)
    if args.mode == "normal":  # a synthetic upload for the lookup test (made-up values)
        up = ROOT / "web" / "e2e" / ".tmp"
        up.mkdir(parents=True, exist_ok=True)
        tables()["root"].iloc[:150].to_csv(up / "upload.csv", index=False)
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=work / "index",
            scorer=None if args.mode == "no-model" else ScriptedScorer(),
            tmp_root=work / "uploads",
            feedback_path=work / "feedback.sqlite",
            web_dist=args.dist,
            max_upload_mb=5,
        )
    )
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
