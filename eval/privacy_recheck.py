"""Phase 8 privacy recheck: re-download a seeded sample of indexed tables and search every
crawl file for their text cell values.

    uv run python -m eval.privacy_recheck [--n 20] [--max-mb 100] [--work-dir data/cache/crawl]

Why: the crawl's own scan keeps cell values in memory only, so a killed crawl process
takes them with it (NEGATIVE_RESULTS, Phase 8). This script rebuilds them for a sample.
Approved by the owner on 2026-12-24 (D-071): about 20 tables, about 100 MB.

For each sampled table (seeded shuffle of the indexed tables, kept while the ledger's
recorded size fits the budget): resolve, download into a temporary folder, read, collect
the text cell values in memory, delete the file in ``finally``. Then search every file in
the crawl folder. Values that occur inside a stored column or table name (a category
"normal" inside a column "static_normal") are counted apart, not searched: a substring hit
on them would prove nothing (first recheck run, NEGATIVE_RESULTS).

Writes nothing into the crawl folder and nothing but counts and table
ids to ``results/phase8_privacy_recheck.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.crawl import audit
from datasetdna.crawl.adapters import DatasetMeta
from datasetdna.index.store import SketchStore
from datasetdna.results import stamp, write_result

RESULT_NAME = "phase8_privacy_recheck"
SEED = 20260101


def sample(sizes: dict[str, int], n: int, max_bytes: int, seed: int = SEED) -> list[str]:
    """A seeded sample of at most ``n`` ids whose recorded sizes sum to at most ``max_bytes``."""
    ids = sorted(sizes)
    random.Random(seed).shuffle(ids)
    out: list[str] = []
    total = 0
    for i in ids:
        if len(out) == n:
            break
        if total + sizes[i] <= max_bytes:
            out.append(i)
            total += sizes[i]
    return sorted(out)


def recorded(folder: Path, hub: str) -> dict[str, tuple[str, int, str | None]]:
    """dataset_id -> (version, bytes, sha256) for the hub's ``ok`` datasets in the ledger."""
    con = sqlite3.connect(f"file:{folder / 'ledger.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT dataset_id, version, n_bytes, sha256 FROM datasets "
            "WHERE hub = ? AND status = 'ok'",
            (hub,),
        ).fetchall()
    finally:
        con.close()
    return {str(d): (str(v), int(b), s) for d, v, b, s in rows}


def run(folder: Path, adapter: Any, hub: str, n: int, max_bytes: int) -> dict[str, Any]:
    with SketchStore(folder / "sketches.sqlite") as store:
        indexed = {t.split(":", 1)[1]: str(store.meta(t).get("name", "")) for t in store.ids()}
    led = recorded(folder, hub)
    sizes = {i: led[i][1] for i in indexed if i in led}
    chosen = sample(sizes, n, max_bytes)
    needles: set[str] = set()
    checked: list[dict[str, Any]] = []
    tmp = Path(tempfile.mkdtemp(prefix="datasetdna-recheck-"))
    try:
        for i in chosen:
            version, _, sha = led[i]
            meta = adapter.resolve(
                DatasetMeta(hub=hub, dataset_id=i, name=indexed[i], version=version)
            )
            path = tmp / f"{hub}_{i}.{meta.file_format}"
            try:
                n_bytes, got_sha = adapter.fetch(meta, path)
                df = adapter.read(meta, path)
                found = audit.collect_needles(df, extra_names=(meta.name, i))
                del df
            finally:
                path.unlink(missing_ok=True)
            needles |= found
            checked.append(
                {
                    "table": f"{hub}:{i}",
                    "bytes": n_bytes,
                    "same_file": got_sha == sha,
                    "text_values": len(found),
                }
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with SketchStore(folder / "sketches.sqlite") as store:
        needles, explained = audit.split_explained(needles, audit.stored_names(store))
    files = audit.written_files([folder])
    hits = audit.scan_files(files, needles)
    return {
        "hub": hub,
        "tables_indexed": len(indexed),
        "tables_rechecked": len(checked),
        "tables_with_text_values": sum(c["text_values"] > 0 for c in checked),
        "bytes_downloaded": sum(c["bytes"] for c in checked),
        "values_checked": len(needles),
        "values_explained_by_names": len(explained),
        "files_scanned": len(files),
        "files_with_hits": len(hits),
        "leftover_data_files": len(audit.leftover_data_files(folder)),
        "tables": checked,
        "pass": not hits and bool(needles),
    }


def main(argv: Sequence[str] | None = None) -> None:
    from benchmark.openml_source import HttpClient
    from datasetdna.config import load_settings
    from datasetdna.crawl.hubs import make_adapter

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--max-mb", type=float, default=100.0)
    parser.add_argument("--hub", default="openml")
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    settings = load_settings()
    folder = args.work_dir or settings.data_cache_dir / "crawl"
    caps = settings.size_caps
    adapter = make_adapter(args.hub, HttpClient(), max_rows=caps.max_rows, max_cols=caps.max_cols)
    out = run(folder, adapter, args.hub, args.n, int(args.max_mb * 1_000_000))
    write_result(RESULT_NAME, out, provenance=stamp())
    print(json.dumps({k: v for k, v in out.items() if k != "tables"}, indent=1))
    if not out["pass"]:
        raise SystemExit("privacy recheck failed")


if __name__ == "__main__":
    main()
