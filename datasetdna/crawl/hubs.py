"""Adapters for OpenML, UCI and PMLB (see `adapters.py` for the protocol).

- **OpenML:** the data list API, paged by offset; licence, Parquet URL and upload date
  from each dataset's description; file size from a HEAD request.
- **UCI:** the list of datasets UCI serves as one CSV; licence from the dataset page;
  the creation year as 1 January of that year (D-068).
- **PMLB:** the summary table on GitHub; a dataset is used only when its metadata links an
  OpenML source whose licence is open (D-068). Its git LFS pointer gives the file size and
  a content hash, used as the version.

All calls go through `benchmark.openml_source.HttpClient`: one request per 0.5 s at most,
backoff on 429 and 5xx, a generic user agent.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from benchmark.base_tables import is_publishable
from benchmark.generate import normalize_frame
from benchmark.openml_source import API as OPENML_API
from benchmark.openml_source import HttpClient, HttpError
from benchmark.openml_source import describe as openml_describe
from datasetdna.collectors import uci
from datasetdna.crawl.adapters import (
    SKIP_LICENCE,
    SKIP_NO_FILE,
    SKIP_NO_SOURCE,
    DatasetMeta,
    Page,
    SkipError,
    offset_cursor,
)

# --------------------------------------------------------------------------- shared


def _quality(item: dict[str, Any], name: str) -> int | None:
    for q in item.get("quality", []):
        if q.get("name") == name:
            try:
                return int(float(q["value"]))
            except (TypeError, ValueError):
                return None
    return None


def _date(text: str | None) -> dt.date | None:
    if not text:
        return None
    try:
        return dt.date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


# --------------------------------------------------------------------------- OpenML


class OpenmlAdapter:
    hub = "openml"

    def __init__(self, client: HttpClient) -> None:
        self.client = client

    def list_page(self, cursor: str | None, size: int) -> Page:
        offset = offset_cursor(cursor)
        url = f"{OPENML_API}/data/list/limit/{size}/offset/{offset}/status/active"
        try:
            body = self.client.get_json(url)
        except HttpError as e:  # OpenML answers 412 "no results" past the end
            if e.status == 412:
                return Page((), None)
            raise
        rows = body.get("data", {}).get("dataset", [])
        items = tuple(
            DatasetMeta(
                hub=self.hub,
                dataset_id=str(r["did"]),
                name=str(r.get("name", "")),
                version=str(r.get("version", "")),
                n_rows=_quality(r, "NumberOfInstances"),
                n_cols=_quality(r, "NumberOfFeatures"),
                page_url=f"https://www.openml.org/d/{r['did']}",
            )
            for r in rows
        )
        return Page(items, str(offset + len(rows)) if len(rows) == size else None)

    def resolve(self, meta: DatasetMeta) -> DatasetMeta:
        d = openml_describe(self.client, int(meta.dataset_id))
        # Indexed locally whatever the licence, as in Phases 1 and 6 (D-018, D-069): only a
        # public release is limited to publishable licences. OpenML's "Public" is visibility.
        licence = str(d.get("licence") or "") or "unspecified"
        url = d.get("parquet_url")
        if not url:
            raise SkipError(SKIP_NO_FILE)
        return meta.with_(
            licence=licence,
            publishable=is_publishable(licence),
            url=str(url),
            n_bytes=self.client.head_size(str(url)),
            upload_date=_date(d.get("upload_date")),
            file_format="parquet",
        )

    def fetch(self, meta: DatasetMeta, dest: Path) -> tuple[int, str]:
        return self.client.download(meta.url, dest)

    def read(self, meta: DatasetMeta, path: Path) -> pd.DataFrame:
        return normalize_frame(pd.read_parquet(path))


# --------------------------------------------------------------------------- UCI


class UciAdapter:
    hub = "uci"
    list_url = f"{uci.API}/datasets/list?filter=python"

    def __init__(self, client: HttpClient, *, max_rows: int, max_cols: int) -> None:
        self.client = client
        self.max_rows = max_rows
        self.max_cols = max_cols
        self._listing: list[dict[str, Any]] | None = None

    def list_page(self, cursor: str | None, size: int) -> Page:
        if self._listing is None:
            body = self.client.get_json(self.list_url)
            self._listing = sorted(body["data"], key=lambda d: int(d["id"]))
        offset = offset_cursor(cursor)
        rows = self._listing[offset : offset + size]
        items = tuple(
            DatasetMeta(
                hub=self.hub,
                dataset_id=str(r["id"]),
                name=str(r.get("name", "")),
                version="",  # filled by resolve (the page's last-updated text)
                url=str(r.get("url") or ""),
                page_url=uci.page_url(int(r["id"])),
                file_format="csv",
            )
            for r in rows
        )
        nxt = offset + len(rows)
        return Page(items, str(nxt) if nxt < len(self._listing) else None)

    def resolve(self, meta: DatasetMeta) -> DatasetMeta:
        m = uci.describe(self.client, int(meta.dataset_id))
        if not m.data_url:
            raise SkipError(SKIP_NO_FILE)
        licence = uci.licence(self.client, m.uci_id) or ""
        if licence not in uci.OPEN_LICENCES:
            raise SkipError(SKIP_LICENCE)
        return meta.with_(
            version=m.last_updated or "1",
            n_rows=m.n_rows,
            n_cols=m.n_cols,
            licence=licence,
            publishable=True,  # only CC BY 4.0 and CC0 pass
            url=m.data_url,
            upload_date=dt.date(m.year, 1, 1) if m.year else None,
            date_year_only=m.year is not None,
        )

    def fetch(self, meta: DatasetMeta, dest: Path) -> tuple[int, str]:
        return self.client.download(meta.url, dest)

    def read(self, meta: DatasetMeta, path: Path) -> pd.DataFrame:
        df = uci.read_csv(path, min_rows=1, max_rows=self.max_rows, max_cols=self.max_cols)
        return normalize_frame(df)


# --------------------------------------------------------------------------- PMLB

PMLB_RAW = "https://raw.githubusercontent.com/EpistasisLab/pmlb/master"
PMLB_MEDIA = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master"
_OPENML_LINK = re.compile(r"openml\.org/(?:d|search\?type=data&id=)/?(\d+)")
_LFS = re.compile(r"^oid sha256:([0-9a-f]{64})\s*$\s*^size (\d+)\s*$", re.MULTILINE)


def parse_pmlb_summary(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def openml_ids_in_metadata(text: str) -> list[int]:
    """OpenML dataset ids linked in a PMLB ``metadata.yaml`` source field."""
    data = yaml.safe_load(text) or {}
    source = str(data.get("source") or "")
    return [int(x) for x in _OPENML_LINK.findall(source)]


def parse_lfs_pointer(text: str) -> tuple[str, int]:
    """(sha256, size) from a git LFS pointer file."""
    m = _LFS.search(text)
    if m is None:
        raise SkipError(SKIP_NO_FILE)
    return m.group(1), int(m.group(2))


class PmlbAdapter:
    hub = "pmlb"

    def __init__(self, client: HttpClient) -> None:
        self.client = client
        self._rows: list[dict[str, str]] | None = None

    def list_page(self, cursor: str | None, size: int) -> Page:
        if self._rows is None:
            text = self.client.get_text(f"{PMLB_RAW}/pmlb/all_summary_stats.tsv")
            self._rows = sorted(parse_pmlb_summary(text), key=lambda r: r["dataset"])
        offset = offset_cursor(cursor)
        rows = self._rows[offset : offset + size]
        items = tuple(
            DatasetMeta(
                hub=self.hub,
                dataset_id=r["dataset"],
                name=r["dataset"],
                version="",  # filled by resolve (the LFS content hash)
                n_rows=int(r["n_instances"]),
                n_cols=int(r["n_features"]) + 1,  # plus the target column
                page_url=f"https://github.com/EpistasisLab/pmlb/tree/master/datasets/{r['dataset']}",
                file_format="tsv.gz",
            )
            for r in rows
        )
        nxt = offset + len(rows)
        return Page(items, str(nxt) if nxt < len(self._rows) else None)

    def resolve(self, meta: DatasetMeta) -> DatasetMeta:
        name = meta.dataset_id
        md = self.client.get_text(f"{PMLB_RAW}/datasets/{name}/metadata.yaml")
        licence = ""
        for oid in openml_ids_in_metadata(md):
            lic = str(openml_describe(self.client, oid).get("licence") or "")
            if is_publishable(lic):
                licence = lic
                break
        if not licence:
            raise SkipError(SKIP_NO_SOURCE)
        sha, size = parse_lfs_pointer(
            self.client.get_text(f"{PMLB_RAW}/datasets/{name}/{name}.tsv.gz")
        )
        return meta.with_(
            version=sha[:16],
            licence=licence,
            publishable=True,  # only a publishable OpenML source passes (D-068)
            url=f"{PMLB_MEDIA}/datasets/{name}/{name}.tsv.gz",
            n_bytes=size,
        )

    def fetch(self, meta: DatasetMeta, dest: Path) -> tuple[int, str]:
        return self.client.download(meta.url, dest)

    def read(self, meta: DatasetMeta, path: Path) -> pd.DataFrame:
        return normalize_frame(pd.read_csv(path, sep="\t", compression="gzip"))


def make_adapter(hub: str, client: HttpClient, *, max_rows: int, max_cols: int) -> Any:
    if hub == "openml":
        return OpenmlAdapter(client)
    if hub == "uci":
        return UciAdapter(client, max_rows=max_rows, max_cols=max_cols)
    if hub == "pmlb":
        return PmlbAdapter(client)
    raise ValueError(f"unknown hub {hub!r}")
