"""SQLite store for table fingerprints (assistant file, D-036).

The store keeps one row per table: its id, a small metadata record and the
``TableSketch`` encoded as JSON. Sketches hold only salted hashes, aggregate
statistics and column names, so the store never holds a raw cell value.

The candidate index (owner's ``lsh.py``) lives in memory. ``SketchStore.build_index``
rebuilds it from the store, so the index survives a restart without its own
file format.

Hashes are 64-bit unsigned integers. Python's ``json`` writes them exactly, and
floats round-trip exactly too (``json`` uses ``repr``), so decoding gives back
an equal ``TableSketch``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from datasetdna.canonical.types import ColumnKind
from datasetdna.fingerprint.column_sketch import ColumnSketch, SketchMethod, ValueSketch
from datasetdna.fingerprint.row_sketch import RowRecord, RowSampling, RowSketch
from datasetdna.fingerprint.table_sketch import FingerprintSettings, TableSketch
from datasetdna.index.lsh import CandidateIndex

FORMAT_VERSION = 1
MetaValue = str | int | float | bool | None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sketches (
    table_id TEXT PRIMARY KEY,
    format_version INTEGER NOT NULL,
    meta TEXT NOT NULL,
    sketch TEXT NOT NULL
)
"""


# --------------------------------------------------------------------------- codec


def _value_to_obj(v: ValueSketch) -> dict[str, Any]:
    return {"method": v.method.value, "k": v.k, "n_distinct": v.n_distinct, "values": v.values}


def _value_from_obj(o: Mapping[str, Any]) -> ValueSketch:
    return ValueSketch(
        method=SketchMethod(o["method"]),
        k=int(o["k"]),
        n_distinct=int(o["n_distinct"]),
        values=tuple(int(x) for x in o["values"]),
    )


def _floats(xs: Any) -> tuple[float, ...] | None:
    return None if xs is None else tuple(float(x) for x in xs)


def _column_to_obj(c: ColumnSketch) -> dict[str, Any]:
    return {
        "name": c.name,
        "kind": c.kind.value,
        "n_rows": c.n_rows,
        "null_rate": c.null_rate,
        "n_distinct": c.n_distinct,
        "decimals": c.decimals,
        "sensitive": c.sensitive,
        "exact": _value_to_obj(c.exact),
        "rounded": [[step, _value_to_obj(v)] for step, v in c.rounded],
        "quantiles": c.quantiles,
        "decimal_hist": c.decimal_hist,
        "patterns": [list(p) for p in c.patterns],
    }


def _column_from_obj(o: Mapping[str, Any]) -> ColumnSketch:
    return ColumnSketch(
        name=str(o["name"]),
        kind=ColumnKind(o["kind"]),
        n_rows=int(o["n_rows"]),
        null_rate=float(o["null_rate"]),
        n_distinct=int(o["n_distinct"]),
        decimals=None if o["decimals"] is None else int(o["decimals"]),
        sensitive=bool(o["sensitive"]),
        exact=_value_from_obj(o["exact"]),
        rounded=tuple((float(step), _value_from_obj(v)) for step, v in o["rounded"]),
        quantiles=_floats(o["quantiles"]),
        decimal_hist=_floats(o["decimal_hist"]),
        patterns=tuple((int(h), float(f)) for h, f in o["patterns"]),
    )


def _rows_to_obj(r: RowSketch | None) -> dict[str, Any] | None:
    if r is None:
        return None
    return {
        "sampling": r.sampling.value,
        "columns": r.columns,
        "anchor_columns": r.anchor_columns,
        "n_rows": r.n_rows,
        "n_scored": r.n_scored,
        "threshold": r.threshold,
        "rows": [[rec.score, rec.exact, rec.coarse] for rec in r.rows],
    }


def _rows_from_obj(o: Mapping[str, Any] | None) -> RowSketch | None:
    if o is None:
        return None
    return RowSketch(
        sampling=RowSampling(o["sampling"]),
        columns=tuple(str(c) for c in o["columns"]),
        anchor_columns=tuple(str(c) for c in o["anchor_columns"]),
        n_rows=int(o["n_rows"]),
        n_scored=int(o["n_scored"]),
        threshold=int(o["threshold"]),
        rows=tuple(
            RowRecord(
                score=int(score),
                exact=tuple(int(h) for h in exact),
                coarse=tuple(int(h) for h in coarse),
            )
            for score, exact, coarse in o["rows"]
        ),
    )


def _settings_to_obj(s: FingerprintSettings) -> dict[str, Any]:
    return {
        "method": s.method.value,
        "resolutions": s.resolutions,
        "row_sampling": None if s.row_sampling is None else s.row_sampling.value,
        "row_rate": s.row_rate,
        "budget_bytes": s.budget_bytes,
    }


def _settings_from_obj(o: Mapping[str, Any]) -> FingerprintSettings:
    return FingerprintSettings(
        method=SketchMethod(o["method"]),
        resolutions=bool(o["resolutions"]),
        row_sampling=None if o["row_sampling"] is None else RowSampling(o["row_sampling"]),
        row_rate=float(o["row_rate"]),
        budget_bytes=int(o["budget_bytes"]),
    )


def sketch_to_json(sketch: TableSketch) -> str:
    """Encode a ``TableSketch`` as compact JSON (decode with ``sketch_from_json``)."""
    obj = {
        "n_rows": sketch.n_rows,
        "columns": [_column_to_obj(c) for c in sketch.columns],
        "dropped": sketch.dropped,
        "rows": _rows_to_obj(sketch.rows),
        "settings": _settings_to_obj(sketch.settings),
        "k": sketch.k,
        "max_levels": sketch.max_levels,
        "max_rows": sketch.max_rows,
        "over_budget": sketch.over_budget,
    }
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def sketch_from_json(text: str) -> TableSketch:
    """Decode JSON written by ``sketch_to_json`` back into an equal ``TableSketch``."""
    o = json.loads(text)
    return TableSketch(
        n_rows=int(o["n_rows"]),
        columns=tuple(_column_from_obj(c) for c in o["columns"]),
        dropped=tuple(str(d) for d in o["dropped"]),
        rows=_rows_from_obj(o["rows"]),
        settings=_settings_from_obj(o["settings"]),
        k=int(o["k"]),
        max_levels=int(o["max_levels"]),
        max_rows=int(o["max_rows"]),
        over_budget=bool(o["over_budget"]),
    )


# --------------------------------------------------------------------------- store


class SketchStore:
    """Table fingerprints in one SQLite file (or ``":memory:"``)."""

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SketchStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def put(
        self,
        table_id: str,
        sketch: TableSketch,
        meta: Mapping[str, MetaValue] | None = None,
    ) -> None:
        """Insert or replace one table's fingerprint.

        ``meta`` holds catalogue facts only (source, licence, upload year...). Values
        must be scalars; never put cell values here.
        """
        meta_obj = dict(meta or {})
        for key, value in meta_obj.items():
            if not isinstance(value, str | int | float | bool | type(None)):
                raise TypeError(f"meta value for {key!r} must be a scalar, got {type(value)}")
        self._conn.execute(
            "INSERT OR REPLACE INTO sketches (table_id, format_version, meta, sketch) "
            "VALUES (?, ?, ?, ?)",
            (
                table_id,
                FORMAT_VERSION,
                json.dumps(meta_obj, sort_keys=True),
                sketch_to_json(sketch),
            ),
        )
        self._conn.commit()

    def _row(self, table_id: str) -> tuple[int, str, str]:
        row = self._conn.execute(
            "SELECT format_version, meta, sketch FROM sketches WHERE table_id = ?", (table_id,)
        ).fetchone()
        if row is None:
            raise KeyError(table_id)
        version, meta, sketch = row
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{table_id!r} was stored with format {version}, this code reads {FORMAT_VERSION}"
            )
        return int(version), str(meta), str(sketch)

    def get(self, table_id: str) -> TableSketch:
        """The stored sketch. Raises ``KeyError`` if the table is not stored."""
        return sketch_from_json(self._row(table_id)[2])

    def meta(self, table_id: str) -> dict[str, MetaValue]:
        """The stored metadata. Raises ``KeyError`` if the table is not stored."""
        loaded: dict[str, MetaValue] = json.loads(self._row(table_id)[1])
        return loaded

    def delete(self, table_id: str) -> None:
        """Remove a table. Raises ``KeyError`` if it is not stored."""
        cur = self._conn.execute("DELETE FROM sketches WHERE table_id = ?", (table_id,))
        self._conn.commit()
        if cur.rowcount == 0:
            raise KeyError(table_id)

    def ids(self) -> list[str]:
        """All stored table ids, sorted."""
        return [r[0] for r in self._conn.execute("SELECT table_id FROM sketches ORDER BY table_id")]

    def items(self) -> Iterator[tuple[str, TableSketch]]:
        """``(table_id, sketch)`` pairs in id order."""
        for table_id in self.ids():
            yield table_id, self.get(table_id)

    def __len__(self) -> int:
        (n,) = self._conn.execute("SELECT COUNT(*) FROM sketches").fetchone()
        return int(n)

    def __contains__(self, table_id: object) -> bool:
        if not isinstance(table_id, str):
            return False
        row = self._conn.execute(
            "SELECT 1 FROM sketches WHERE table_id = ?", (table_id,)
        ).fetchone()
        return row is not None

    def build_index(self) -> CandidateIndex:
        """A fresh candidate index holding every stored table, added in id order."""
        index = CandidateIndex()
        for table_id, sketch in self.items():
            index.add(table_id, sketch)
        return index
