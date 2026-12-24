"""Privacy audit for a crawl: no cell value and no raw file may outlive fingerprinting.

The crawler hands this module the string values it saw while each table was in memory
(``collect_needles``). After the crawl, every file it wrote is searched for them
(``scan_files``). The needles themselves are never written anywhere.

Static checks need no needles: no raw data file is left in the crawl folder
(``leftover_data_files``), and the sketch store's metadata keys are the expected ones
(``unexpected_meta_keys``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from datasetdna.index.store import SketchStore

MIN_LEN = 6  # shorter strings ("male", "north") occur in ordinary text by chance
MAX_PER_TABLE = 300
DATA_SUFFIXES = (".parquet", ".pq", ".csv", ".tsv", ".gz", ".arff", ".part", ".xlsx", ".zip")
META_KEYS = frozenset(
    {
        "hub",
        "name",
        "version",
        "licence",
        "publishable",
        "source_url",
        "n_rows",
        "n_cols",
        "upload_date",
        "date_year_only",
    }
)
_WORDY = re.compile(r"[A-Za-z]")


def collect_needles(df: pd.DataFrame, *, extra_names: Sequence[str] = ()) -> set[str]:
    """Distinct text cell values worth searching for: at least MIN_LEN characters, with a
    letter, and not a column or dataset name (names are metadata and may be stored)."""
    names = {str(c) for c in df.columns} | {str(n) for n in extra_names}
    out: set[str] = set()
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_string_dtype(s.dtype) or s.dtype == object):
            continue
        for raw in s.dropna().astype(str).unique()[:MAX_PER_TABLE]:
            v = str(raw).strip()
            if len(v) >= MIN_LEN and _WORDY.search(v) and v not in names:
                out.add(v)
    return out


def written_files(roots: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files += sorted(p for p in root.rglob("*") if p.is_file())
    return files


def scan_files(files: Iterable[Path], needles: Iterable[str]) -> dict[str, int]:
    """How many needles appear in each file (UTF-8 bytes). An empty dict is a pass."""
    encoded = [n.encode("utf-8") for n in needles]
    hits: dict[str, int] = {}
    for f in files:
        data = f.read_bytes()
        n = sum(1 for e in encoded if e in data)
        if n:
            hits[str(f)] = n
    return hits


def leftover_data_files(root: Path) -> list[str]:
    return [str(p) for p in written_files([root]) if p.name.lower().endswith(DATA_SUFFIXES)]


def unexpected_meta_keys(store: SketchStore) -> list[str]:
    keys: set[str] = set()
    for tid in store.ids():
        keys |= set(store.meta(tid)) - META_KEYS
    return sorted(keys)


def privacy_report(folder: Path, needles: Iterable[str], store: SketchStore) -> dict[str, object]:
    """The crawl's own privacy scan, saved in ``last_crawl.json`` (counts and paths only)."""
    needles = list(needles)
    files = written_files([folder])
    return {
        "needles_checked": len(needles),
        "files_scanned": len(files),
        "files_with_hits": scan_files(files, needles),
        "leftover_data_files": leftover_data_files(folder),
        "unexpected_meta_keys": unexpected_meta_keys(store),
    }
