"""A small, content-chosen sample of whole rows, as salted hashes.

Contract: docs/contracts/row_sketch.md (v1.0).

Design choices:
1. A row is picked by its own content, via a score built only from its
   cells, never from its position or from any other row. A parent and its
   shuffled, row-sampled, column-dropped or rounded child therefore pick the
   same underlying rows.
2. Every kept row stores both an exact hash and a coarse ("anchor") hash per
   column (D-028). Scoring and the default estimator use the coarse hash, so
   a numeric column rounded in a child still picks the same rows; a caller
   that knows a column was transformed can ask the estimator to match on
   coarse hashes there too.
3. The threshold is always "one below the first score that doesn't fit", so
   a tie (many rows sharing a score) is never split across the cut.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from datasetdna.canonical.types import ColumnKind
from datasetdna.fingerprint.column_sketch import mix64
from datasetdna.fingerprint.hashing import (
    MISSING_HASH,
    hash_column,
    hash_value,
    round_to_step,
)

if TYPE_CHECKING:
    from datasetdna.canonical.canonicalize import CanonicalTable

ROW_SEED = 0x243F6A8885A308D3
ANCHOR_SIG_FIGS = 2
DEFAULT_ROW_RATE = 1 / 16
DEFAULT_MAX_ROWS = 256
ROW_SKETCH_OVERHEAD_BYTES = 64
NO_THRESHOLD = -1


class RowSampling(StrEnum):
    RATE = "rate"
    BOTTOM = "bottom"


@dataclass(frozen=True)
class RowRecord:
    score: int
    exact: tuple[int, ...]
    coarse: tuple[int, ...]


@dataclass(frozen=True)
class RowSketch:
    sampling: RowSampling
    columns: tuple[str, ...]
    anchor_columns: tuple[str, ...]
    n_rows: int
    n_scored: int
    threshold: int
    rows: tuple[RowRecord, ...] = field(default_factory=tuple)

    def size_bytes(self) -> int:
        return ROW_SKETCH_OVERHEAD_BYTES + len(self.rows) * (8 + 16 * len(self.columns))


def anchor_value(x: float) -> float:
    """Round ``x`` to ``ANCHOR_SIG_FIGS`` significant figures, half away from zero."""
    if x == 0:
        return 0.0
    # The exponent comes from the number's own text, never math.log10, so a
    # value like 1000.0 (whose log10 can land a hair under 3.0) is never
    # mistaken for 999.999...
    text = f"{abs(x):.17e}"
    exponent = int(text.split("e")[1])
    step = float(f"1e{exponent - ANCHOR_SIG_FIGS + 1}")
    if step == 0.0:
        return float(x)
    return round_to_step(x, step)


def rate_threshold(rate: float) -> int:
    """The score cutoff that keeps roughly a ``rate`` fraction of scored rows."""
    if not (0 < rate <= 1):
        raise ValueError(f"rate must be in (0, 1], got {rate!r}")
    return min(2**64 - 1, int(rate * 2**64))


def anchor_hashes(values: pd.Series, kind: ColumnKind, salt: str) -> np.ndarray:
    """The coarse hash of each cell of ``values``; the index is ignored."""
    if kind != ColumnKind.NUMERIC:
        hashes: np.ndarray = hash_column(values, salt)
        return hashes
    out = np.zeros(len(values), dtype=np.uint64)
    missing = values.isna().to_numpy()
    for i, v in enumerate(values):
        if missing[i]:
            continue
        out[i] = hash_value(anchor_value(float(v)), salt)
    return out


def _row_scores(coarse_by_anchor_column: list[np.ndarray], n_rows: int) -> list[int | None]:
    scores: list[int | None] = []
    seed = np.uint64(ROW_SEED)
    for i in range(n_rows):
        cells = [int(col[i]) for col in coarse_by_anchor_column if int(col[i]) != MISSING_HASH]
        if not cells:
            scores.append(None)
            continue
        mixed = mix64(np.array(cells, dtype=np.uint64) ^ seed)
        scores.append(int(mixed.min()))
    return scores


def sketch_rows(
    table: CanonicalTable,
    *,
    salt: str,
    sampling: RowSampling = RowSampling.BOTTOM,
    rate: float = DEFAULT_ROW_RATE,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> RowSketch:
    """A content-chosen sample of ``table``'s rows."""
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows!r}")
    if not (0 < rate <= 1):
        raise ValueError(f"rate must be in (0, 1], got {rate!r}")

    infos = {c.name: c for c in table.columns}
    columns = tuple(table.data.columns)
    anchor_columns = tuple(name for name in columns if not infos[name].low_cardinality)

    exact_by_col = {name: hash_column(table.data[name], salt) for name in columns}
    coarse_by_col = {
        name: anchor_hashes(table.data[name], infos[name].kind, salt) for name in columns
    }

    n_rows = table.n_rows
    scores = _row_scores([coarse_by_col[name] for name in anchor_columns], n_rows)
    n_scored = sum(1 for s in scores if s is not None)

    base = rate_threshold(rate) if sampling == RowSampling.RATE else (2**64 - 1)
    kept_scores = sorted(s for s in scores if s is not None and s <= base)

    if max_rows == 0:
        threshold = NO_THRESHOLD
    elif len(kept_scores) <= max_rows:
        threshold = base
    else:
        threshold = kept_scores[max_rows] - 1

    rows: list[RowRecord] = []
    if max_rows != 0:
        for i in range(n_rows):
            s = scores[i]
            if s is None or s > threshold:
                continue
            exact = tuple(int(exact_by_col[name][i]) for name in columns)
            coarse = tuple(int(coarse_by_col[name][i]) for name in columns)
            rows.append(RowRecord(score=s, exact=exact, coarse=coarse))
    rows.sort(key=lambda r: (r.score, r.exact, r.coarse))

    return RowSketch(
        sampling=sampling,
        columns=columns,
        anchor_columns=anchor_columns,
        n_rows=n_rows,
        n_scored=n_scored,
        threshold=threshold,
        rows=tuple(rows),
    )


def _row_key(record: RowRecord, fields: list[tuple[int, bool]]) -> tuple[int, ...]:
    return tuple(record.coarse[i] if is_coarse else record.exact[i] for i, is_coarse in fields)


def estimate_row_containment(
    child: RowSketch,
    parent: RowSketch,
    column_map: Mapping[str, str],
    coarse: Collection[str] = (),
) -> float:
    """The estimated share of ``child``'s rows that also appear in ``parent``."""
    if not column_map:
        raise ValueError("column_map must not be empty")
    coarse_set = set(coarse)
    for key in column_map:
        if key not in child.columns:
            raise ValueError(f"{key!r} is not a column of child")
    for value in column_map.values():
        if value not in parent.columns:
            raise ValueError(f"{value!r} is not a column of parent")
    for name in coarse_set:
        if name not in column_map:
            raise ValueError(f"{name!r} in coarse is not a key of column_map")

    child_idx = {name: i for i, name in enumerate(child.columns)}
    parent_idx = {name: i for i, name in enumerate(parent.columns)}
    pairs: list[tuple[int, int, bool]] = [
        (child_idx[k], parent_idx[v], k in coarse_set) for k, v in column_map.items()
    ]
    child_fields = [(ci, is_coarse) for ci, _, is_coarse in pairs]
    parent_fields = [(pi, is_coarse) for _, pi, is_coarse in pairs]

    t = min(child.threshold, parent.threshold)
    parent_keys = {_row_key(r, parent_fields) for r in parent.rows if r.score <= t}

    candidates = [r for r in child.rows if r.score <= t]
    if not candidates:
        return 0.0

    matched = sum(1 for r in candidates if _row_key(r, child_fields) in parent_keys)
    return matched / len(candidates)
