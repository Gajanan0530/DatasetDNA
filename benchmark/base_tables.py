"""Base-table registry for the benchmark: which public tables we use, their licences and families.

The registry (``benchmark/base_tables.yaml``) holds metadata only and is committed.
Raw tables are cached in the gitignored ``data/cache/`` (D-004) and never committed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from benchmark.openml_source import HttpClient

REGISTRY_PATH = Path(__file__).with_name("base_tables.yaml")
KNOWN_DUPLICATES_PATH = Path(__file__).with_name("known_duplicates.yaml")

# Licences we treat as clearly allowing redistribution of derived artifacts (hashes,
# sketches) in a public release. OpenML spells them many ways ("CC0: Public Domain",
# "CC 0: Public Domain", "CC BY 4.0"), so we compare a normalized form. Anything else,
# including OpenML's generic "Public", defaults to publishable = False (spec:
# non-negotiable 3; decision D-018).
PUBLISHABLE_LICENCES = {"cc0", "cc0publicdomain", "publicdomain", "ccby", "ccby40"}


class BaseTable(BaseModel):
    """One public source table. Metadata only: no cell values."""

    id: str  # e.g. "openml:31"
    hub: str
    hub_id: int
    name: str
    version: int
    licence: str
    publishable: bool
    upload_date: str
    original_data_url: str | None = None
    target: str | None = None
    n_rows: int
    n_cols: int
    n_missing: int = 0
    parquet_url: str
    parquet_bytes: int | None = None
    sha256: str | None = None  # of the Parquet file, recorded on first download
    family_id: str = ""
    suites: list[str] = Field(default_factory=list)


class Registry(BaseModel):
    source: str
    tables: list[BaseTable]

    def total_bytes(self) -> int:
        return sum(t.parquet_bytes or 0 for t in self.tables)

    def families(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for t in self.tables:
            out.setdefault(t.family_id, []).append(t.id)
        return out


# ----------------------------------------------------------------------------- naming


def normalize_name(name: str) -> str:
    """'195_auto_price' -> 'autoprice'; 'credit-g' -> 'creditg'; 'kr-vs-kp' -> 'krvskp'."""
    stripped = re.sub(r"^\d+_", "", name.strip())
    return re.sub(r"[^0-9a-z]", "", stripped.lower())


def normalize_url(url: str | None) -> str | None:
    if not url:
        return None
    u = url.strip().lower()
    u = re.sub(r"^[a-z]+://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = u.split("#")[0].rstrip("/")
    # The query string is kept: some sources tell datasets apart only there
    # (KEEL "dataset.php?cod=105" vs "?cod=72", OpenML "search?...&id=541").
    return u or None


# Normalized URL prefixes of pages that list MANY datasets (a portal or a whole
# collection), so sharing one says nothing about shared data. Found by inspecting the
# multi-table families of the first registry build (decision D-019).
GENERIC_SOURCE_URL_PREFIXES = (
    "openml.org/search",
    "openml.org/d/",
    "automl.chalearn.org/data",
    "stern.nyu.edu/~jsimonof/analcatdata",
    "dcc.fc.up.pt/~ltorgo/regression/datasets.html",
)


def is_specific_source_url(normalized_url: str) -> bool:
    return not normalized_url.startswith(GENERIC_SOURCE_URL_PREFIXES)


def normalize_licence(licence: str) -> str:
    """'CC 0: Public Domain' -> 'cc0publicdomain'; 'CC BY 4.0' -> 'ccby40'."""
    return re.sub(r"[^0-9a-z]", "", licence.lower())


def is_publishable(licence: str) -> bool:
    return normalize_licence(licence) in PUBLISHABLE_LICENCES


def load_known_duplicates(path: Path = KNOWN_DUPLICATES_PATH) -> list[set[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    groups = list(data["groups"]) + list(data.get("local_groups") or [])
    return [{normalize_name(n) for n in group} for group in groups]


# ----------------------------------------------------------------------------- families


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # keep the smaller id as root so family ids are deterministic
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def assign_families(tables: list[BaseTable], known_duplicates: list[set[str]]) -> list[BaseTable]:
    """Group tables that are probably the same underlying data into one family.

    Two tables share a family if any of these match:
    1. the same normalized name (e.g. two OpenML versions of 'credit-g'),
    2. the same normalized original source URL, unless that URL is a generic
       collection page (GENERIC_SOURCE_URL_PREFIXES),
    3. names in one known-duplicate group (PMLB issue 167).
    The family id is "fam:<smallest member id>", so it is stable across runs.
    """
    uf = _UnionFind(t.id for t in tables)
    by_key: dict[str, str] = {}

    def link(key: str, table_id: str) -> None:
        if key in by_key:
            uf.union(by_key[key], table_id)
        else:
            by_key[key] = table_id

    group_of: dict[str, int] = {}
    for gi, group in enumerate(known_duplicates):
        for n in group:
            group_of[n] = gi

    for t in tables:
        norm = normalize_name(t.name)
        link(f"name:{norm}", t.id)
        url = normalize_url(t.original_data_url)
        if url and is_specific_source_url(url):
            link(f"url:{url}", t.id)
        if norm in group_of:
            link(f"dup:{group_of[norm]}", t.id)

    out = []
    for t in tables:
        out.append(t.model_copy(update={"family_id": f"fam:{uf.find(t.id)}"}))
    return out


# ----------------------------------------------------------------------------- registry IO


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Registry.model_validate(data)


def save_registry(registry: Registry, path: Path = REGISTRY_PATH) -> None:
    header = (
        "# Base-table registry (metadata only, no data).\n"
        "# Generated by benchmark/build_registry.py.\n"
        "# Do not edit by hand except to record a reviewed licence decision.\n"
    )
    body = yaml.safe_dump(registry.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    path.write_text(header + body, encoding="utf-8")


# ----------------------------------------------------------------------------- cache


class ChecksumMismatchError(RuntimeError):
    pass


def cache_path(table: BaseTable, cache_dir: Path) -> Path:
    return cache_dir / table.hub / f"{table.hub_id}.parquet"


def has_parquet_footer(path: Path) -> bool:
    """A complete Parquet file starts and ends with the magic bytes b"PAR1".

    A matching download size is not enough: OpenML serves two truncated files whose HEAD
    size matches the truncated length (docs/NEGATIVE_RESULTS.md)."""
    size = path.stat().st_size
    if size < 8:
        return False
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, 2)
        tail = fh.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def ensure_cached(table: BaseTable, client: HttpClient, cache_dir: Path) -> tuple[Path, str, int]:
    """Download the table's Parquet into the local cache if needed.

    Returns (path, sha256, size). If the registry already records a sha256, a mismatch raises
    ``ChecksumMismatchError`` and the bad file is deleted.
    """
    import hashlib

    path = cache_path(table, cache_dir)
    if path.exists():
        data = path.read_bytes()
        sha, size = hashlib.sha256(data).hexdigest(), len(data)
    else:
        size, sha = client.download(table.parquet_url, path)
    if table.sha256 is not None and table.sha256 != sha:
        path.unlink(missing_ok=True)
        raise ChecksumMismatchError(f"{table.id}: expected {table.sha256}, got {sha}")
    return path, sha, size
