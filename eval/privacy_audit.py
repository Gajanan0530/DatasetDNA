"""Phase 8 privacy audit of a crawl folder: nothing but hashes, sketches and metadata.

    uv run python -m eval.privacy_audit [--work-dir data/cache/crawl]

Checks, each a pass or a fail:

1. **Cell values:** the crawl's own scan (``last_crawl.json``, written by
   ``datasetdna crawl``) searched every file in the folder for every text cell value seen
   during the crawl (held in memory only) and found none.
2. **Raw files:** no data file (Parquet, CSV, TSV, gzip, ARFF, partial download) is left.
3. **Sketch metadata:** every stored key is one of the expected metadata keys.
4. **Ledger reasons:** every recorded reason is a reason code or an error class name, never
   a free-text message (messages can quote cell values).

Writes ``results/phase8_privacy_audit.json``. Counts only; no file contents.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.config import load_settings
from datasetdna.crawl import audit
from datasetdna.index.store import SketchStore
from datasetdna.results import stamp, write_result

RESULT_NAME = "phase8_privacy_audit"
REASON = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")  # a code or a class name, one word


def ledger_reasons(path: Path) -> list[str]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return [r[0] for r in con.execute("SELECT DISTINCT reason FROM datasets") if r[0]]
    finally:
        con.close()


def run(folder: Path) -> dict[str, Any]:
    crawl = json.loads((folder / "last_crawl.json").read_text("utf-8"))
    priv = crawl["privacy"]
    with SketchStore(folder / "sketches.sqlite") as store:
        meta_extra = audit.unexpected_meta_keys(store)
        tables = len(store.ids())
    reasons = ledger_reasons(folder / "ledger.sqlite")
    leftover = audit.leftover_data_files(folder)
    checks = {
        "cell_values": {
            "pass": priv["needles_checked"] > 0 and not priv["files_with_hits"],
            "values_checked": priv["needles_checked"],
            "files_scanned": priv["files_scanned"],
            "files_with_hits": len(priv["files_with_hits"]),
            # The values come from the tables fetched in the last crawl process only;
            # a killed process's values are gone (they are never written down).
            "tables_covered": priv.get("tables_in_value_scan", crawl.get("fetched_ok", 0)),
            "tables_indexed": tables,
        },
        "raw_files": {"pass": not leftover, "left": len(leftover)},
        "sketch_metadata": {"pass": not meta_extra, "unexpected_keys": meta_extra},
        "ledger_reasons": {
            "pass": all(REASON.match(r) for r in reasons),
            "distinct": sorted(reasons),
        },
    }
    return {
        "hub": crawl["hub"],
        "tables_indexed": tables,
        "checks": checks,
        "pass": all(c["pass"] for c in checks.values()),
        "value_scan_complete": checks["cell_values"]["tables_covered"] >= tables,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    folder = args.work_dir or load_settings().data_cache_dir / "crawl"
    out = run(folder)
    write_result(RESULT_NAME, out, provenance=stamp())
    print(json.dumps(out, indent=1))
    if not out["pass"]:
        raise SystemExit("privacy audit failed")


if __name__ == "__main__":
    main()
