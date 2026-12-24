"""A small client for the UCI Machine Learning Repository (archive.ics.uci.edu).

Metadata comes from the JSON API (``/api/dataset?id=``). The licence is read from the
dataset's web page, because the API does not return it. Only CSV files that UCI serves
directly (``/static/public/<id>/data.csv``) are used: a dataset with no such file is
skipped and counted, never guessed. Raw files are the caller's to delete after sketching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from benchmark.openml_source import HttpClient

UCI_ROOT = "https://archive.ics.uci.edu"
API = f"{UCI_ROOT}/api"

# Licences UCI shows, by the path of their Creative Commons link.
_CC_PATHS = {
    "by/4.0": "CC BY 4.0",
    "publicdomain/zero/1.0": "CC0 1.0",
    "by-nc/4.0": "CC BY-NC 4.0",
    "by-sa/4.0": "CC BY-SA 4.0",
}
OPEN_LICENCES = frozenset({"CC BY 4.0", "CC0 1.0"})
_CC_LINK = re.compile(
    r"creativecommons\.org/(?:licenses/([a-z-]+/[0-9.]+)|(publicdomain/zero/[0-9.]+))"
)


class UciSkipError(RuntimeError):
    """A UCI dataset that cannot be used as is (no CSV, licence, size). Counted, not fatal."""


@dataclass(frozen=True)
class UciMeta:
    uci_id: int
    name: str
    page_url: str
    data_url: str | None
    n_rows: int | None
    n_cols: int | None
    target: str | None
    slug: str = ""  # last part of the page URL, e.g. 'statlog+german+credit+data'
    year: int | None = None  # year_of_dataset_creation (D-068: used as 1 January)
    last_updated: str = ""  # the page's 'last updated' text, used as a version marker


def page_url(uci_id: int) -> str:
    return f"{UCI_ROOT}/dataset/{uci_id}"


def describe(client: HttpClient, uci_id: int) -> UciMeta:
    body: dict[str, Any] = client.get_json(f"{API}/dataset?id={uci_id}")
    if body.get("status") != 200 or "data" not in body:
        raise UciSkipError(f"uci:{uci_id}: API status {body.get('status')}")
    return parse_meta(body["data"])


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_meta(d: dict[str, Any]) -> UciMeta:
    target = d.get("target_col")
    if isinstance(target, str):  # the API sends a Python-style list as text: "['class']"
        names = re.findall(r"'([^']*)'", target)
        target = names[0] if len(names) == 1 else None
    elif isinstance(target, list):
        target = str(target[0]) if len(target) == 1 else None
    return UciMeta(
        uci_id=int(d["uci_id"]),
        name=str(d["name"]),
        page_url=page_url(int(d["uci_id"])),
        data_url=d.get("data_url") or None,
        n_rows=_int_or_none(d.get("num_instances")),
        n_cols=_int_or_none(d.get("num_features")),
        target=target,
        slug=str(d.get("repository_url") or "").rstrip("/").rsplit("/", 1)[-1],
        year=_int_or_none(d.get("year_of_dataset_creation")),
        last_updated=str(d.get("last_updated") or ""),
    )


def licence_from_page(html: str) -> str | None:
    """The Creative Commons licence linked on a dataset page, or None if there is none."""
    for m in _CC_LINK.finditer(html):
        name = _CC_PATHS.get(m.group(1) or m.group(2))
        if name:
            return name
    return None


def licence(client: HttpClient, uci_id: int) -> str | None:
    return licence_from_page(client.get_text(page_url(uci_id)))


def read_csv(path: Path, *, min_rows: int, max_rows: int, max_cols: int) -> pd.DataFrame:
    """Read a UCI CSV with its header row. Raise UciSkipError if it is outside the size caps."""
    df = pd.read_csv(path, low_memory=False)
    if df.columns.duplicated().any():
        raise UciSkipError(f"{path.name}: duplicate column names")
    if any(str(c).startswith("Unnamed: ") for c in df.columns):
        raise UciSkipError(f"{path.name}: a column has no header")
    rows, cols = df.shape
    if not min_rows <= rows <= max_rows:
        raise UciSkipError(f"{path.name}: {rows} rows, outside [{min_rows}, {max_rows}]")
    if cols > max_cols:
        raise UciSkipError(f"{path.name}: {cols} columns, over {max_cols}")
    return df
