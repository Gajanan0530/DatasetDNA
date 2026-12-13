"""Download base tables from the registry into the gitignored local cache (D-004).

    uv run python -m benchmark.fetch_base_tables --limit 10   # measure first
    uv run python -m benchmark.fetch_base_tables              # all (owner approval if > 1 GB)

Records each file's sha256 back into the registry, so later runs verify the same bytes.
Writes ``results/phase1_fetch_<label>.json``. Refuses to start if the registry's known
size exceeds the budget, unless ``--allow-over-budget`` is given (spec: ask before > 1 GB).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from benchmark.base_tables import (
    REGISTRY_PATH,
    Registry,
    ensure_cached,
    has_parquet_footer,
    load_registry,
    save_registry,
)
from benchmark.openml_source import HttpClient
from datasetdna.config import load_settings
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import stamp, write_result

log = get_logger("benchmark.fetch_base_tables")
BUDGET_BYTES = 1_000_000_000  # 1 GB: above this, the owner must approve (CLAUDE.md)


class OverBudgetError(RuntimeError):
    pass


def select(registry: Registry, limit: int | None) -> list[int]:
    """Indexes of tables to fetch, in registry order (sorted by OpenML id, so deterministic)."""
    idx = list(range(len(registry.tables)))
    return idx if limit is None else idx[:limit]


def fetch(
    registry: Registry,
    client: HttpClient,
    cache_dir: Path,
    *,
    limit: int | None = None,
    allow_over_budget: bool = False,
) -> tuple[Registry, dict[str, Any]]:
    chosen = select(registry, limit)
    planned = sum(registry.tables[i].parquet_bytes or 0 for i in chosen)
    if planned > BUDGET_BYTES and not allow_over_budget:
        raise OverBudgetError(f"planned {planned} bytes exceeds the {BUDGET_BYTES}-byte budget")

    tables = list(registry.tables)
    fetched_bytes = 0
    failures: dict[str, str] = {}
    incomplete: list[str] = []  # downloaded as served, but not a complete Parquet file
    start = time.monotonic()
    for i in chosen:
        t = tables[i]
        try:
            path, sha, size = ensure_cached(t, client, cache_dir)
        except Exception as e:  # recorded, not hidden; the run continues
            failures[t.id] = f"{type(e).__name__}: {e}"
            log.warning("fetch failed", extra={"table": t.id, "error": str(e)})
            continue
        fetched_bytes += size
        if not has_parquet_footer(path):
            incomplete.append(t.id)
            log.warning("incomplete parquet (no footer)", extra={"table": t.id})
        tables[i] = t.model_copy(update={"sha256": sha, "parquet_bytes": size})
    elapsed = time.monotonic() - start

    updated = registry.model_copy(update={"tables": tables})
    summary = {
        "n_requested": len(chosen),
        "n_ok": len(chosen) - len(failures),
        "failures": failures,
        "incomplete_parquet": sorted(incomplete),
        "bytes_fetched": fetched_bytes,
        "bytes_planned_from_head": planned,
        "registry_bytes_total_known": updated.total_bytes(),
        "registry_tables_with_unknown_size": sum(t.parquet_bytes is None for t in updated.tables),
        "seconds": round(elapsed, 1),
    }
    return updated, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--allow-over-budget", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)
    provenance = stamp(settings.seed)  # before any file is written
    registry = load_registry(args.registry)
    updated, summary = fetch(
        registry,
        HttpClient(),
        settings.data_cache_dir,
        limit=args.limit,
        allow_over_budget=args.allow_over_budget,
    )
    save_registry(updated, args.registry)
    label = f"sample{args.limit}" if args.limit else "all"
    path = write_result(f"phase1_fetch_{label}", summary, provenance=provenance)
    print(f"fetched {summary['n_ok']}/{summary['n_requested']}; wrote {path}")
    return 0 if not summary["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
