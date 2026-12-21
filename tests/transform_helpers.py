"""Hand-made column sketches for the transform-detector tests (loop 6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tests.owner import import_owner_module

cs = import_owner_module("datasetdna.fingerprint.column_sketch")
ct = import_owner_module("datasetdna.canonical.types")

NUMERIC = ct.ColumnKind.NUMERIC
CATEGORICAL = ct.ColumnKind.CATEGORICAL
TEXT = ct.ColumnKind.TEXT
BOOLEAN = ct.ColumnKind.BOOLEAN

# Big enough that hand-made sketches are never cut: every set operation is exact.
DEFAULT_K = 256

# Nineteen evenly spread quantiles of a smooth parent column, 10 to 100.
BASE_Q: tuple[float, ...] = tuple(10.0 + 5.0 * i for i in range(19))


def vs(
    hashes: Sequence[int],
    *,
    k: int | None = None,
    n_distinct: int | None = None,
    method: Any = None,
) -> Any:
    """A value sketch holding ``hashes`` (sorted), as a bottom-k sketch by default."""
    values = tuple(sorted(hashes))
    return cs.ValueSketch(
        method=method or cs.SketchMethod.BOTTOMK,
        k=k if k is not None else max(DEFAULT_K, len(values)),
        n_distinct=n_distinct if n_distinct is not None else len(values),
        values=values,
    )


def col(
    hashes: Sequence[int] = (),
    *,
    kind: Any = None,
    n_distinct: int | None = None,
    null_rate: float = 0.0,
    decimals: int | None = 0,
    quantiles: Sequence[float] | None = None,
    rounded: Sequence[tuple[float, Any]] = (),
    exact: Any = None,
    name: str = "c",
) -> Any:
    """A hand-made ``ColumnSketch``. ``n_distinct`` defaults to the hash count."""
    exact_vs = exact if exact is not None else vs(hashes)
    return cs.ColumnSketch(
        name=name,
        kind=kind or NUMERIC,
        n_rows=1000,
        null_rate=null_rate,
        n_distinct=n_distinct if n_distinct is not None else exact_vs.n_distinct,
        decimals=decimals,
        sensitive=False,
        exact=exact_vs,
        rounded=tuple(rounded),
        quantiles=tuple(quantiles) if quantiles is not None else None,
        decimal_hist=None,
    )


def num(
    hashes: Sequence[int] = (),
    *,
    quantiles: Sequence[float] | None = BASE_Q,
    **kwargs: Any,
) -> Any:
    """A numeric column sketch, with ``BASE_Q`` quantiles unless told otherwise."""
    return col(hashes, kind=NUMERIC, quantiles=quantiles, **kwargs)


def cat(hashes: Sequence[int] = (), *, kind: Any = None, **kwargs: Any) -> Any:
    """A categorical column sketch: no quantiles, no decimals."""
    kwargs.setdefault("decimals", None)
    return col(hashes, kind=kind or CATEGORICAL, quantiles=None, **kwargs)
