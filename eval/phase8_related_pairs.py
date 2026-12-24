"""List the related pairs in the crawl's latest verdicts, by table name (metadata only).

    uv run python -m eval.phase8_related_pairs [--work-dir data/cache/crawl]

Writes ``results/phase8_crawl_related_pairs.json``: for every pair the frozen model calls
related, the two table ids and names, the type, the direction and the probabilities.
Names, types and probabilities only; no cell values.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.config import load_settings
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from datasetdna.results import stamp, write_result

RESULT_NAME = "phase8_crawl_related_pairs"


def run(folder: Path) -> dict[str, Any]:
    with SketchStore(folder / "sketches.sqlite") as store:
        names = {t: str(store.meta(t).get("name", "")) for t in store.ids()}
    with GraphStore(folder / "graph.sqlite") as graphs:
        edges = graphs.edges()
    related = [e for e in edges if e.edge_type != "UNRELATED"]
    return {
        "tables": len(names),
        "pairs_scored": len(edges),
        "by_type": dict(sorted(Counter(e.edge_type for e in edges).items())),
        "related": [
            {
                "a": e.a,
                "a_name": names.get(e.a, ""),
                "b": e.b,
                "b_name": names.get(e.b, ""),
                "type": e.edge_type,
                "direction": e.direction,
                "p_related": round(e.p_related, 3),
                "p_direction": round(e.p_direction, 3),
            }
            for e in sorted(related, key=lambda e: (e.a, e.b))
        ],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out = run(args.work_dir or load_settings().data_cache_dir / "crawl")
    write_result(RESULT_NAME, out, provenance=stamp())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
