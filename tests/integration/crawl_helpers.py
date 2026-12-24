"""A fake hub and scorer for crawler tests: small seeded tables, no network."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from datasetdna.crawl.adapters import DatasetMeta, Page, offset_cursor
from datasetdna.graph.schema import Edge
from tests.tables import make_table

SENTINEL = "SENTINEL-cell-value-7f3a"  # must never reach any file the crawl writes


def hub_tables() -> dict[str, pd.DataFrame]:
    base = make_table(300, seed=1)
    base["secret"] = pd.Series([f"{SENTINEL}-{i % 7}" for i in range(300)], dtype="string")
    return {
        "a": base,
        "b": base.iloc[:200].reset_index(drop=True),  # a row subset of a
        "c": make_table(250, seed=9),
    }


class Crash(BaseException):
    """Not an Exception: the crawler must not swallow it (like a killed process)."""


@dataclass
class FakeHub:
    tables: dict[str, pd.DataFrame]
    versions: dict[str, str] = field(default_factory=dict)
    fail_read: set[str] = field(default_factory=set)
    crash_on: set[str] = field(default_factory=set)
    listed_rows: dict[str, int] = field(default_factory=dict)
    hub: str = "fake"
    fetched: list[str] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)

    def ids(self) -> list[str]:
        return sorted(self.tables)

    def list_page(self, cursor: str | None, size: int) -> Page:
        off = offset_cursor(cursor)
        ids = self.ids()[off : off + size]
        items = tuple(
            DatasetMeta(
                hub=self.hub,
                dataset_id=i,
                name=f"table {i}",
                version=self.versions.get(i, "1"),
                n_rows=self.listed_rows.get(i),
            )
            for i in ids
        )
        nxt = off + len(ids)
        return Page(items, str(nxt) if nxt < len(self.tables) else None)

    def _bytes(self, i: str) -> bytes:
        return self.tables[i].to_parquet(index=False)

    def resolve(self, meta: DatasetMeta) -> DatasetMeta:
        self.resolved.append(meta.dataset_id)
        return meta.with_(
            licence="CC0",
            publishable=True,
            url=f"https://fake.test/{meta.dataset_id}",
            n_bytes=len(self._bytes(meta.dataset_id)),
        )

    def fetch(self, meta: DatasetMeta, dest: Path) -> tuple[int, str]:
        if meta.dataset_id in self.crash_on:
            raise Crash
        self.fetched.append(meta.dataset_id)
        body = self._bytes(meta.dataset_id)
        dest.write_bytes(body)
        return len(body), hashlib.sha256(body).hexdigest()

    def read(self, meta: DatasetMeta, path: Path) -> pd.DataFrame:
        assert path.exists()
        if meta.dataset_id in self.fail_read:
            raise ValueError(f"could not convert {SENTINEL!r} to float")  # quotes a cell
        return pd.read_parquet(path)


@dataclass
class FakeScorer:
    calls: list[list[tuple[str, str]]] = field(default_factory=list)

    def __call__(self, sketches: Mapping[str, Any], pairs: Sequence[tuple[str, str]]) -> list[Edge]:
        self.calls.append(list(pairs))
        assert all(a in sketches and b in sketches for a, b in pairs)
        return [
            Edge(
                a=a,
                b=b,
                p_related=0.9,
                edge_type="PARENT_OF",
                direction="A_IS_PARENT",
                p_direction=0.9,
                evidence=("shares 5 of 6 columns",),
            )
            for a, b in pairs
        ]
