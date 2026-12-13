"""Build ``benchmark/base_tables.yaml`` from OpenML benchmark suites. Metadata only.

    uv run python -m benchmark.build_registry            # default suites
    uv run python -m benchmark.build_registry --no-sizes # skip HEAD size lookups

Sizes come from HTTP HEAD (Content-Length), so nothing is downloaded here.
Writes a summary to ``results/phase1_registry_summary.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.base_tables import (
    REGISTRY_PATH,
    BaseTable,
    Registry,
    assign_families,
    is_publishable,
    load_known_duplicates,
    save_registry,
)
from benchmark.openml_source import HttpClient, describe, list_qualities, study_data_ids
from datasetdna.config import Settings, load_settings
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import stamp, write_result

log = get_logger("benchmark.build_registry")

# OpenML suites (study ids), checked 2026-12-13 against https://www.openml.org/api/v1/json/study/<id>
DEFAULT_SUITES: dict[int, str] = {
    99: "OpenML-CC18",
    271: "amlb-classification-all",
    269: "amlb-regression",
    353: "OpenML-CTR23",
}


def candidate_from_openml(
    desc: dict[str, Any], quality: dict[str, float], suites: list[str]
) -> BaseTable | None:
    """Turn one OpenML description into a BaseTable, or None if it lacks what we need."""
    if desc.get("status") != "active" or not desc.get("parquet_url"):
        return None
    if "NumberOfInstances" not in quality or "NumberOfFeatures" not in quality:
        return None
    licence = str(desc.get("licence") or "unknown")
    return BaseTable(
        id=f"openml:{int(desc['id'])}",
        hub="openml",
        hub_id=int(desc["id"]),
        name=str(desc["name"]),
        version=int(desc.get("version", 1)),
        licence=licence,
        publishable=is_publishable(licence),
        upload_date=str(desc.get("upload_date", "")),
        original_data_url=desc.get("original_data_url") or None,
        target=desc.get("default_target_attribute") or None,
        n_rows=int(quality["NumberOfInstances"]),
        n_cols=int(quality["NumberOfFeatures"]),
        n_missing=int(quality.get("NumberOfMissingValues", 0)),
        parquet_url=str(desc["parquet_url"]),
        suites=sorted(suites),
    )


def exclusion_reason(table: BaseTable | None, settings: Settings) -> str | None:
    if table is None:
        return "inactive_or_no_parquet_or_no_qualities"
    if not settings.is_within_caps(table.n_rows, table.n_cols):
        return "outside_size_caps"
    return None


def build(
    client: HttpClient, suites: dict[int, str], settings: Settings, with_sizes: bool = True
) -> tuple[Registry, dict[str, Any]]:
    membership: dict[int, list[str]] = {}
    for study_id, alias in suites.items():
        for did in study_data_ids(client, study_id):
            membership.setdefault(did, []).append(alias)
    ids = sorted(membership)
    log.info("candidates", extra={"n": len(ids)})

    qualities = list_qualities(client, ids)
    kept: list[BaseTable] = []
    excluded: Counter[str] = Counter()
    for did in ids:
        table = candidate_from_openml(
            describe(client, did), qualities.get(did, {}), membership[did]
        )
        reason = exclusion_reason(table, settings)
        if reason is not None or table is None:
            excluded[reason or "unknown"] += 1
            continue
        if with_sizes:
            table = table.model_copy(update={"parquet_bytes": client.head_size(table.parquet_url)})
        kept.append(table)

    kept = assign_families(kept, load_known_duplicates())
    registry = Registry(source="openml suites " + ", ".join(sorted(suites.values())), tables=kept)
    fams = registry.families()
    summary: dict[str, Any] = {
        "suites": {str(k): v for k, v in suites.items()},
        "n_candidates": len(ids),
        "n_kept": len(kept),
        "excluded": dict(excluded),
        "n_families": len(fams),
        "n_multi_table_families": sum(1 for m in fams.values() if len(m) > 1),
        "n_publishable": sum(t.publishable for t in kept),
        "licences": dict(Counter(t.licence for t in kept).most_common()),
        "parquet_bytes_total": registry.total_bytes() if with_sizes else None,
        "parquet_bytes_unknown": sum(t.parquet_bytes is None for t in kept) if with_sizes else None,
        "n_rows_total": sum(t.n_rows for t in kept),
        "http_requests": client.requests_made,
    }
    return registry, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--no-sizes", action="store_true", help="skip HEAD size lookups")
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)
    provenance = stamp(settings.seed)  # before any file is written
    registry, summary = build(HttpClient(), DEFAULT_SUITES, settings, with_sizes=not args.no_sizes)
    save_registry(registry, args.out)
    path = write_result("phase1_registry_summary", summary, provenance=provenance)
    print(f"wrote {args.out} ({summary['n_kept']} tables) and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
