"""The lineage graph on disk: model verdicts and built graphs in one SQLite file.

Two tables:
- ``edges``: one model verdict (`Edge`) per unordered pair, keyed by the sorted ids.
  A new verdict for a pair replaces the old one. This is what the crawler (Phase 8)
  updates incrementally.
- ``graphs``: each built `Graph`, as schema-v1 JSON, with a build number. The newest is
  what the API serves (Phase 9).

Same style as `datasetdna/index/store.py`. Nothing stored here holds a cell value
(D-063).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from datasetdna.graph.schema import SCHEMA_VERSION, Edge, Graph

_SCHEMA = """
CREATE TABLE IF NOT EXISTS edges (
    a TEXT NOT NULL,
    b TEXT NOT NULL,
    edge TEXT NOT NULL,
    PRIMARY KEY (a, b)
);
CREATE TABLE IF NOT EXISTS graphs (
    build INTEGER PRIMARY KEY AUTOINCREMENT,
    schema_version TEXT NOT NULL,
    graph TEXT NOT NULL
);
"""


def export_json(graph: Graph) -> str:
    """The graph as schema-v1 JSON (stable: the builder sorts every list)."""
    return graph.model_dump_json(indent=1) + "\n"


class GraphStore:
    """Model verdicts and built graphs in one SQLite file (or ``":memory:"``)."""

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ edges

    def put_edges(self, edges: Iterable[Edge]) -> int:
        """Insert or replace verdicts; returns how many were written."""
        rows = [(*sorted((e.a, e.b)), e.model_dump_json()) for e in edges]
        self._conn.executemany("INSERT OR REPLACE INTO edges (a, b, edge) VALUES (?, ?, ?)", rows)
        self._conn.commit()
        return len(rows)

    def edges(self) -> list[Edge]:
        cur = self._conn.execute("SELECT edge FROM edges ORDER BY a, b")
        return [Edge.model_validate_json(r[0]) for r in cur]

    def delete_edges_of(self, table_id: str) -> int:
        """Remove every verdict that involves ``table_id``; returns how many."""
        cur = self._conn.execute("DELETE FROM edges WHERE a = ? OR b = ?", (table_id, table_id))
        self._conn.commit()
        return cur.rowcount

    # ------------------------------------------------------------------ graphs

    def save_graph(self, graph: Graph) -> int:
        """Store a built graph; returns its build number."""
        cur = self._conn.execute(
            "INSERT INTO graphs (schema_version, graph) VALUES (?, ?)",
            (graph.schema_version, export_json(graph)),
        )
        self._conn.commit()
        if cur.lastrowid is None:  # pragma: no cover (sqlite always sets it on INSERT)
            raise RuntimeError("no build number")
        return cur.lastrowid

    def latest_graph(self) -> Graph | None:
        row = self._conn.execute(
            "SELECT schema_version, graph FROM graphs ORDER BY build DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        if row[0] != SCHEMA_VERSION:
            raise ValueError(
                f"stored graph has schema {row[0]!r}, this code reads {SCHEMA_VERSION!r}"
            )
        return Graph.model_validate_json(row[1])
