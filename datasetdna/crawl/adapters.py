"""What every hub adapter offers the crawler, and the types they share.

An adapter answers three questions about one hub, in the order the crawler asks them:

1. ``list_page(cursor, size)``: which datasets are there? Cheap listing metadata only
   (id, name, version, maybe rows and columns), plus the cursor of the next page.
2. ``resolve(meta)``: may we download this one, and how big is it? Fills in the licence,
   the file URL, the file size and the upload date. Raises `SkipError` with a reason code
   when the hub itself says no (no file, no open licence).
3. ``fetch(meta, dest)`` then ``read(meta, path)``: download the raw file and read it into
   a DataFrame. The crawler deletes the file right after.

Metadata only flows through here into storage. Reason codes are fixed words, never
messages that could quote a cell value.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import pandas as pd

# Reason codes a crawl can record for a skipped dataset (see filters.py for the size ones).
SKIP_NO_FILE = "no_file"
SKIP_LICENCE = "licence"
SKIP_NO_SOURCE = "no_open_source"


class SkipError(RuntimeError):
    """A dataset the crawler must not use, for a reason the hub's metadata gives."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class DatasetMeta:
    """One dataset as the crawler sees it. Metadata only."""

    hub: str
    dataset_id: str
    name: str
    version: str
    n_rows: int | None = None
    n_cols: int | None = None
    licence: str = ""
    publishable: bool = False  # may its sketches go into a public release (D-018)
    url: str = ""  # the raw file to download
    n_bytes: int | None = None  # file size, when the hub tells us before download
    upload_date: dt.date | None = None
    date_year_only: bool = False  # True when only the year is known (UCI, D-068)
    page_url: str = ""  # human-readable source page
    file_format: str = "parquet"  # parquet | csv | tsv.gz

    @property
    def table_id(self) -> str:
        return f"{self.hub}:{self.dataset_id}"

    def with_(self, **changes: object) -> DatasetMeta:
        return replace(self, **changes)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Page:
    items: tuple[DatasetMeta, ...]
    next_cursor: str | None  # None: the listing is exhausted


class HubAdapter(Protocol):
    hub: str

    def list_page(self, cursor: str | None, size: int) -> Page: ...

    def resolve(self, meta: DatasetMeta) -> DatasetMeta: ...

    def fetch(self, meta: DatasetMeta, dest: Path) -> tuple[int, str]: ...

    def read(self, meta: DatasetMeta, path: Path) -> pd.DataFrame: ...


def offset_cursor(cursor: str | None) -> int:
    """Adapters that page by offset store it as a decimal string."""
    if cursor is None:
        return 0
    if not cursor.isdigit():
        raise ValueError(f"not an offset cursor: {cursor!r}")
    return int(cursor)
