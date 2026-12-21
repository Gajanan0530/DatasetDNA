"""Hand-made sketches for the candidate-index tests (loop 5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tests.owner import import_owner_module

cs = import_owner_module("datasetdna.fingerprint.column_sketch")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
ct = import_owner_module("datasetdna.canonical.types")


def col(
    name: str,
    hashes: Sequence[int],
    *,
    sensitive: bool = False,
    method: Any = None,
) -> Any:
    """A hand-made column sketch whose exact value sketch holds ``hashes``."""
    values = tuple(sorted(hashes))
    vs = cs.ValueSketch(
        method=method or cs.SketchMethod.BOTTOMK,
        k=max(16, len(values)),
        n_distinct=len(values),
        values=values,
    )
    return cs.ColumnSketch(
        name=name,
        kind=ct.ColumnKind.NUMERIC,
        n_rows=100,
        null_rate=0.0,
        n_distinct=len(values),
        decimals=0,
        sensitive=sensitive,
        exact=vs,
    )


def table(*columns: Any) -> Any:
    return ts.TableSketch(
        n_rows=100,
        columns=tuple(columns),
        dropped=(),
        rows=None,
        settings=ts.D3,
        k=16,
        max_levels=0,
        max_rows=0,
        over_budget=False,
    )
