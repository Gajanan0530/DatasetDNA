"""Build ``benchmark/uci_tables.yaml``: UCI base tables for the cross-hub model (D-057).

    uv run python -m benchmark.build_uci_registry            # metadata, licences, cache
    uv run python -m benchmark.build_uci_registry --dry-run  # list what would be used

Rules:
- Only datasets UCI serves as one CSV (``/api/datasets/list?filter=python``).
- Only open licences read from the dataset page (CC BY 4.0, CC0); others are skipped.
- **No overlap with the OpenML side.** A UCI dataset is left out if it is a member of a
  real family, or if its name or page matches the source page or name of any OpenML
  benchmark base or real-family table. The cross-hub model must not train on the data it
  is tested on (`overlap_reason`).
- Within the size caps of the config, and readable with a header row.

Raw CSVs are converted to Parquet in the local cache (``data/cache/uci/<id>.parquet``),
the same benchmark-generation exception as the OpenML bases (D-004). Never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from benchmark import real_families as rf
from benchmark.base_tables import (
    BaseTable,
    Registry,
    assign_families,
    cache_path,
    load_known_duplicates,
    load_registry,
    save_registry,
)
from benchmark.openml_source import HttpClient
from datasetdna.collectors import uci
from datasetdna.config import Settings, load_settings
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import stamp, write_result

log = get_logger(__name__)
UCI_REGISTRY_PATH = Path(__file__).with_name("uci_tables.yaml")
LIST_URL = f"{uci.API}/datasets/list?filter=python"
MAX_TOTAL_BYTES = 1_000_000_000  # CLAUDE.md: ask the owner before downloading over 1 GB
_UCI_OLD = re.compile(r"ics\.uci\.edu/ml/datasets/([^?#]+)", re.I)
_UCI_NEW = re.compile(r"ics\.uci\.edu/dataset/(\d+)", re.I)
MIN_CONTAIN = 8  # a name this long inside another counts as a match ("steelplatesfault")

# Same data as an OpenML base, found by hand on 2026-12-23; the name rules miss them.
MANUAL_OVERLAPS: dict[int, str] = {
    81: "Pen-Based Recognition of Handwritten Digits is pendigits (openml:32)",
    147: "Statlog (Image Segmentation) is segment (openml:40984)",
    172: "Ozone Level Detection is ozone-level-8hr (openml:1487)",
}


def norm(text: str) -> str:
    """Lowercase letters and digits only: 'Statlog (Heart)' -> 'statlogheart'."""
    return re.sub(r"[^a-z0-9]", "", text.lower().replace("+", ""))


def openml_side_keys(urls: Iterable[str | None], names: Iterable[str]) -> tuple[set[str], set[int]]:
    """Normalized UCI page names and UCI ids that the OpenML side points at, plus its names."""
    keys: set[str] = {norm(n) for n in names if norm(n)}
    ids: set[int] = set()
    for u in urls:
        if not u:
            continue
        for m in _UCI_OLD.finditer(u):
            keys.add(norm(m.group(1)))
        for m in _UCI_NEW.finditer(u):
            ids.add(int(m.group(1)))
    return keys, ids


def overlap_reason(
    uci_id: int, name: str, page_slug: str, keys: set[str], ids: set[int], members: set[str]
) -> str | None:
    """Why this UCI dataset may not train the cross-hub model, or None if it may."""
    if f"uci:{uci_id}" in members:
        return "a real-family member"
    if uci_id in MANUAL_OVERLAPS:
        return MANUAL_OVERLAPS[uci_id]
    if uci_id in ids:
        return "an OpenML table links its UCI page"
    for k in (norm(name), norm(page_slug)):
        if k and k in keys:
            return f"matches an OpenML source page or name ({k})"
    u = norm(name)
    for k in sorted(keys):
        if min(len(k), len(u)) >= MIN_CONTAIN and (k in u or u in k):
            return f"name contains or is inside an OpenML name ({k}); excluded to be safe"
    return None


def to_base_table(meta: uci.UciMeta, licence: str, shape: tuple[int, int], n_missing: int,
                  sha: str) -> BaseTable:  # fmt: skip
    return BaseTable(
        id=f"uci:{meta.uci_id}",
        hub="uci",
        hub_id=meta.uci_id,
        name=meta.name,
        version=1,
        licence=licence,
        publishable=licence in uci.OPEN_LICENCES,
        upload_date="",
        original_data_url=meta.page_url,
        target=meta.target,
        n_rows=shape[0],
        n_cols=shape[1],
        n_missing=n_missing,
        parquet_url=meta.data_url or "",
        sha256=sha,
        family_id="",
        suites=["uci-python-list"],
    )


def fetch_one(
    client: HttpClient, meta: uci.UciMeta, licence: str, settings: Settings
) -> tuple[BaseTable, int]:
    """Download the CSV, check it, save it as Parquet in the cache, delete the CSV."""
    caps = settings.size_caps
    dest = settings.data_cache_dir / "uci" / f"{meta.uci_id}.parquet"
    raw = dest.with_suffix(".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():  # cached by an earlier run: reuse it, download nothing
        df = pd.read_parquet(dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        return to_base_table(meta, licence, df.shape, int(df.isna().sum().sum()), sha), 0
    try:
        nbytes, _ = client.download(meta.data_url or "", raw)
        df = uci.read_csv(raw, min_rows=caps.min_rows, max_rows=caps.max_rows,
                          max_cols=caps.max_cols)  # fmt: skip
        if df.shape[1] < caps.min_cols:
            raise uci.UciSkipError(f"uci:{meta.uci_id}: {df.shape[1]} columns")
        df.columns = [str(c) for c in df.columns]
        for col in df.columns:  # Parquet needs one type per column
            if df[col].dtype == object:
                df[col] = df[col].astype("string")
        df.to_parquet(dest, index=False)
    finally:
        raw.unlink(missing_ok=True)
        raw.with_suffix(".csv.part").unlink(missing_ok=True)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return to_base_table(meta, licence, df.shape, int(df.isna().sum().sum()), sha), nbytes


def build(client: HttpClient, settings: Settings, dry_run: bool) -> dict[str, Any]:
    fams = rf.load_families()
    members = set(fams.members())
    registry = load_registry()
    names = [t.name for t in registry.tables]
    urls: list[str | None] = [t.original_data_url for t in registry.tables]
    from eval import phase6_sketch as s6  # names of the family tables (metadata only)

    names += [i.name for i in s6.load_tables().values() if i.name]
    keys, ids = openml_side_keys(urls, names)

    listing: list[dict[str, Any]] = client.get_json(LIST_URL)["data"]
    tables: list[BaseTable] = []
    downloaded = 0
    skipped: dict[str, str] = {}
    for item in sorted(listing, key=lambda d: int(d["id"])):
        uid = int(item["id"])
        try:
            meta = uci.describe(client, uid)
            why = overlap_reason(uid, meta.name, meta.slug, keys, ids, members)
            if why:
                raise uci.UciSkipError(why)
            if meta.n_rows is not None and meta.n_rows < settings.size_caps.min_rows:
                raise uci.UciSkipError(f"{meta.n_rows} rows listed")
            lic = uci.licence(client, uid) or "unknown"
            if lic not in uci.OPEN_LICENCES:
                raise uci.UciSkipError(f"licence {lic}")
            if dry_run:
                log.info("would_use", extra={"id": uid, "title": meta.name})
                continue
            table, nbytes = fetch_one(client, meta, lic, settings)
            tables.append(table)
            downloaded += nbytes
            if downloaded > MAX_TOTAL_BYTES:
                raise SystemExit(f"downloads passed {MAX_TOTAL_BYTES} bytes; ask the owner first")
            log.info("uci_cached", extra={"id": uid, "title": meta.name})
        except Exception as exc:  # counted and recorded, never silently dropped
            skipped[f"uci:{uid}"] = str(exc)[:200]
    summary = {
        "listed": len(listing),
        "used": len(tables),
        "skipped": len(skipped),
        "downloaded_bytes": downloaded,
        "skip_reasons": skipped,
    }
    if not dry_run:
        tables = assign_families(tables, load_known_duplicates())
        save_registry(
            Registry(source="uci api datasets/list?filter=python", tables=tables),
            UCI_REGISTRY_PATH,
        )
        write_result("phase6_uci_registry", summary, provenance=stamp())
    return summary


def check_cache(registry: Registry, settings: Settings) -> list[str]:
    """Ids whose cached Parquet is missing (e.g. on a fresh clone)."""
    return [t.id for t in registry.tables if not cache_path(t, settings.data_cache_dir).exists()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    out = build(HttpClient(min_interval=1.0), load_settings(), args.dry_run)
    print({k: v for k, v in out.items() if k != "skip_reasons"})


if __name__ == "__main__":
    main()
