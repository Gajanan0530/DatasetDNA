"""Build benchmark v1 from the cached base tables.

Usage: ``uv run python -m benchmark.build_benchmark [--version v1]``

Writes ``benchmark/manifests/<version>/`` (recipes and hashes only, no data) and
``results/benchmark_<version>_stats.json``. Every pair is replayed once to check that both
tables materialize; the shapes go into the stats file, cell values never leave memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benchmark.base_tables import REGISTRY_PATH, BaseTable, cache_path, load_registry
from benchmark.generate import GenConfig, generate, normalize_frame, summarize
from benchmark.manifest import MANIFEST_ROOT, write_manifest
from benchmark.recipes import PairRecipe, TableRef, materialize, table_digest
from datasetdna.config import load_settings
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import stamp, write_result

log = get_logger(__name__)


class CachedLoader:
    """Loads base tables from the local Parquet cache, keeping a few in memory."""

    def __init__(self, tables: dict[str, BaseTable], cache_dir: Path, keep: int = 4) -> None:
        self.tables = tables
        self.cache_dir = cache_dir
        self.keep = keep
        self._mem: dict[str, pd.DataFrame] = {}

    def __call__(self, base_id: str) -> pd.DataFrame:
        if base_id not in self._mem:
            if len(self._mem) >= self.keep:
                self._mem.pop(next(iter(self._mem)))
            path = cache_path(self.tables[base_id], self.cache_dir)
            self._mem[base_id] = normalize_frame(pd.read_parquet(path))
        return self._mem[base_id].copy()


def verify_pairs(pairs: list[PairRecipe], load: CachedLoader) -> dict[str, Any]:
    """Replay every pair. Returns shape statistics and the ids of pairs that failed."""
    cache: dict[str, tuple[int, int]] = {}
    digests: dict[str, str] = {}
    failed: list[str] = []

    def shape(ref: TableRef) -> tuple[int, int]:
        k = ref.key()
        if k not in cache:
            df = materialize(ref, load)
            cache[k] = (int(df.shape[0]), int(df.shape[1]))
            digests[k] = table_digest(df)
        return cache[k]

    # Group by base so each base table is loaded once.
    for p in sorted(pairs, key=lambda p: (p.a.base_id, p.b.base_id, p.pair_id)):
        try:
            shape(p.a)
            shape(p.b)
        except Exception as exc:  # recorded, never silently dropped
            log.warning("replay_failed", extra={"pair": p.pair_id, "err": type(exc).__name__})
            failed.append(p.pair_id)
    rows = np.array([s[0] for s in cache.values()])
    cols = np.array([s[1] for s in cache.values()])
    return {
        "n_distinct_tables": len(cache),
        "rows": {"min": int(rows.min()), "median": float(np.median(rows)), "max": int(rows.max())},
        "cols": {"min": int(cols.min()), "median": float(np.median(cols)), "max": int(cols.max())},
        "n_failed_pairs": len(failed),
        "failed_pairs": sorted(failed),
        "digests": dict(sorted(digests.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument(
        "--manifest-root",
        type=Path,
        default=MANIFEST_ROOT,
        help="where to write; `make reproduce` builds into scratch and compares (D-076)",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)
    provenance = stamp(settings.seed)
    out_dir = args.manifest_root / args.version
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; the test split is frozen. Pick a new version.")

    registry = load_registry(args.registry)
    present = [t for t in registry.tables if cache_path(t, settings.data_cache_dir).exists()]
    missing = sorted(t.id for t in registry.tables if t not in present)
    loader = CachedLoader({t.id: t for t in registry.tables}, settings.data_cache_dir)
    cfg = GenConfig(seed=settings.seed)

    pairs, report, split_of = generate(registry, lambda t: loader(t.id), cfg)
    check = verify_pairs(pairs, loader)
    if check["n_failed_pairs"]:
        bad = set(check["failed_pairs"])
        pairs = [p for p in pairs if p.pair_id not in bad]

    registry_sha = hashlib.sha256(args.registry.read_bytes()).hexdigest()
    meta = {
        "version": args.version,
        "seed": cfg.seed,
        "generator_config": cfg.__dict__ | {"chain_length_weights": list(cfg.chain_length_weights)},
        "registry_sha256": registry_sha,
        "split_rule": (
            "families ordered by stable hash with salt split-v1, filled 70/15/15 by tables"
        ),
        "base_split": dict(sorted(split_of.items())),
        "git_sha": provenance["git_sha"],
    }
    digests = check.pop("digests")
    manifest = write_manifest(pairs, out_dir, meta)
    digest_path = out_dir / "table_digests.json"
    digest_path.write_text(json.dumps(digests, indent=1, sort_keys=True) + "\n", "utf-8")

    stats = summarize(pairs)
    stats |= {
        "n_bases_in_registry": len(registry.tables),
        "n_bases_missing_from_cache": len(missing),
        "n_bases_used": report.n_bases_used,
        "skipped_bases": report.skipped,
        "chain_sampling_failures": report.chain_failures,
        "base_tables_by_split": dict(sorted(Counter(split_of.values()).items())),
        "materialization": check,
        "manifest_sha256": {s: i["sha256"] for s, i in manifest["splits"].items()},
        "table_digests_sha256": hashlib.sha256(digest_path.read_bytes()).hexdigest(),
    }
    path = write_result(f"benchmark_{args.version}_stats", stats, provenance=provenance)
    print(f"wrote {out_dir} ({stats['n_pairs']} pairs) and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
