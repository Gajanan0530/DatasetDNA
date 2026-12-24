"""Which datasets the crawler may download: size and licence rules, each with a reason code.

Run twice: on the listing (rows and columns, when the hub lists them) and after `resolve`
(licence and file size). Unknown sizes pass the listing check; the table's real shape is
checked again after reading. Reason codes are fixed words, stored in the crawl ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

from datasetdna.config import SizeCaps
from datasetdna.crawl.adapters import SKIP_LICENCE, SKIP_NO_FILE, DatasetMeta

TOO_FEW_ROWS = "too_few_rows"
TOO_MANY_ROWS = "too_many_rows"
TOO_FEW_COLS = "too_few_cols"
TOO_MANY_COLS = "too_many_cols"
FILE_TOO_BIG = "file_too_big"
DEFAULT_MAX_FILE_MB = 200  # one file may not eat most of a crawl's budget


@dataclass(frozen=True)
class Filters:
    caps: SizeCaps
    max_file_bytes: int = DEFAULT_MAX_FILE_MB * 1_000_000

    def shape(self, n_rows: int | None, n_cols: int | None) -> str | None:
        """The reason a table of this shape is refused, or None. Unknown sizes pass."""
        c = self.caps
        if n_rows is not None and n_rows < c.min_rows:
            return TOO_FEW_ROWS
        if n_rows is not None and n_rows > c.max_rows:
            return TOO_MANY_ROWS
        if n_cols is not None and n_cols < c.min_cols:
            return TOO_FEW_COLS
        if n_cols is not None and n_cols > c.max_cols:
            return TOO_MANY_COLS
        return None

    def listed(self, meta: DatasetMeta) -> str | None:
        return self.shape(meta.n_rows, meta.n_cols)

    def resolved(self, meta: DatasetMeta) -> str | None:
        if not meta.licence:
            return SKIP_LICENCE
        if not meta.url:
            return SKIP_NO_FILE
        if meta.n_bytes is not None and meta.n_bytes > self.max_file_bytes:
            return FILE_TOO_BIG
        return self.shape(meta.n_rows, meta.n_cols)
