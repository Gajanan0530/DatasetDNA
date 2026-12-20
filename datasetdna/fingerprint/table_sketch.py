"""One table's whole fingerprint: every column sketch, plus a row sketch, in budget.

Contract: docs/contracts/table_sketch.md (v1.0).

Design choices:
1. This is the one place the 32 KiB size budget (D-025) is enforced. When a
   table doesn't fit, it shrinks through a fixed list of steps (D-029) —
   first the value-set sketch size ``k``, then the resolution-ladder depth,
   then the row-sketch cap — and keeps every column regardless; a table that
   still doesn't fit at the smallest step is flagged ``over_budget`` instead.
2. The three designs the experiment compares (D1, D2, D3) are just three
   ``FingerprintSettings`` values.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

from datasetdna.canonical.types import ColumnInfo
from datasetdna.fingerprint.column_sketch import (
    ColumnSketch,
    SketchMethod,
    ValueSketch,
    sketch_column,
)

# _compute_row_data/_rows_from_data are private to row_sketch.py by
# convention, not by accident: this module shares them on purpose, so it
# can hash and score a table's rows once and reuse that across every
# shrink step's row cap instead of rebuilding per step.
from datasetdna.fingerprint.row_sketch import (
    DEFAULT_ROW_RATE,
    RowSampling,
    RowSketch,
    _compute_row_data,
    _rows_from_data,
)

if TYPE_CHECKING:
    from datasetdna.canonical.canonicalize import CanonicalTable

DEFAULT_BUDGET_BYTES = 32 * 1024
TABLE_OVERHEAD_BYTES = 128
SHRINK_STEPS: tuple[tuple[int, int, int], ...] = (
    (128, 12, 256),
    (64, 12, 256),
    (32, 12, 256),
    (16, 12, 256),
    (16, 6, 256),
    (16, 3, 256),
    (16, 0, 256),
    (16, 0, 128),
    (16, 0, 64),
    (16, 0, 32),
    (16, 0, 0),
    (8, 0, 0),
)


@dataclass(frozen=True)
class FingerprintSettings:
    method: SketchMethod = SketchMethod.BOTTOMK
    resolutions: bool = True
    row_sampling: RowSampling | None = RowSampling.BOTTOM
    row_rate: float = DEFAULT_ROW_RATE
    budget_bytes: int = DEFAULT_BUDGET_BYTES


D1 = FingerprintSettings(method=SketchMethod.MINHASH, resolutions=False, row_sampling=None)
D2 = FingerprintSettings(
    method=SketchMethod.MINHASH, resolutions=True, row_sampling=RowSampling.RATE
)
D3 = FingerprintSettings(
    method=SketchMethod.BOTTOMK, resolutions=True, row_sampling=RowSampling.BOTTOM
)


@dataclass(frozen=True)
class TableSketch:
    n_rows: int
    columns: tuple[ColumnSketch, ...]
    dropped: tuple[str, ...]
    rows: RowSketch | None
    settings: FingerprintSettings
    k: int
    max_levels: int
    max_rows: int
    over_budget: bool

    def size_bytes(self) -> int:
        total = TABLE_OVERHEAD_BYTES + sum(c.size_bytes() for c in self.columns)
        if self.rows is not None:
            total += self.rows.size_bytes()
        return total

    def column(self, name: str) -> ColumnSketch:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)


def _max_step() -> tuple[int, int, int]:
    """The step with the largest ``k`` and ``max_levels`` (always ``SHRINK_STEPS[0]``).

    Every other step's column sketch is a prefix of the one built at this
    step (loop 3's prefix properties for bottom-k, MinHash and the
    resolution ladder), so building once here and slicing down is exactly
    equivalent to rebuilding from scratch at every step, just far cheaper.
    """
    return max(SHRINK_STEPS, key=lambda s: (s[0], s[1]))


def _shrink_value_sketch(vs: ValueSketch, k: int) -> ValueSketch:
    if k >= vs.k:
        return vs
    return ValueSketch(method=vs.method, k=k, n_distinct=vs.n_distinct, values=vs.values[:k])


def _shrink_column_sketch(full: ColumnSketch, k: int, max_levels: int) -> ColumnSketch:
    exact = _shrink_value_sketch(full.exact, k)
    rounded = tuple((step, _shrink_value_sketch(vs, k)) for step, vs in full.rounded[:max_levels])
    if exact == full.exact and rounded == full.rounded:
        return full
    return dataclasses.replace(full, exact=exact, rounded=rounded)


def _full_columns(
    table: CanonicalTable,
    infos: dict[str, ColumnInfo],
    salt: str,
    settings: FingerprintSettings,
) -> tuple[ColumnSketch, ...]:
    k, max_levels, _ = _max_step()
    return tuple(
        sketch_column(
            table.data[name],
            infos[name],
            salt=salt,
            method=settings.method,
            k=k,
            resolutions=settings.resolutions,
            max_levels=max_levels,
        )
        for name in table.data.columns
    )


def sketch_table(
    table: CanonicalTable,
    *,
    salt: str,
    settings: FingerprintSettings | None = None,
) -> TableSketch:
    """The whole fingerprint of ``table``, shrunk to fit ``settings.budget_bytes``."""
    if settings is None:
        settings = FingerprintSettings()
    if settings.budget_bytes < 1:
        raise ValueError(f"budget_bytes must be >= 1, got {settings.budget_bytes!r}")

    infos = {c.name: c for c in table.columns if c.kept}
    dropped = tuple(c.name for c in table.columns if not c.kept)

    full_columns = _full_columns(table, infos, salt, settings)

    # Hashing and scoring every row is the expensive part of a row sketch,
    # and neither depends on the row cap, so it happens once per table here
    # rather than once per shrink step.
    row_data = (
        None
        if settings.row_sampling is None
        else _compute_row_data(
            table, salt=salt, sampling=settings.row_sampling, rate=settings.row_rate
        )
    )
    row_cache: dict[int, RowSketch | None] = {}

    def rows_for(max_rows: int) -> RowSketch | None:
        if row_data is None:
            return None
        assert settings.row_sampling is not None
        if max_rows not in row_cache:
            row_cache[max_rows] = _rows_from_data(row_data, settings.row_sampling, max_rows)
        return row_cache[max_rows]

    last_step = SHRINK_STEPS[-1]
    last_columns: tuple[ColumnSketch, ...] = ()
    last_rows: RowSketch | None = None
    for step in SHRINK_STEPS:
        k, max_levels, max_rows = step
        columns = tuple(_shrink_column_sketch(c, k, max_levels) for c in full_columns)
        rows = rows_for(max_rows)
        size = TABLE_OVERHEAD_BYTES + sum(c.size_bytes() for c in columns)
        if rows is not None:
            size += rows.size_bytes()
        if size <= settings.budget_bytes:
            return TableSketch(
                n_rows=table.n_rows,
                columns=columns,
                dropped=dropped,
                rows=rows,
                settings=settings,
                k=k,
                max_levels=max_levels,
                max_rows=max_rows,
                over_budget=False,
            )
        last_step, last_columns, last_rows = step, columns, rows

    k, max_levels, max_rows = last_step
    return TableSketch(
        n_rows=table.n_rows,
        columns=last_columns,
        dropped=dropped,
        rows=last_rows,
        settings=settings,
        k=k,
        max_levels=max_levels,
        max_rows=max_rows,
        over_budget=True,
    )


def fits_budget(sketch: TableSketch) -> bool:
    """Whether ``sketch`` is within its own settings' budget."""
    return sketch.size_bytes() <= sketch.settings.budget_bytes
