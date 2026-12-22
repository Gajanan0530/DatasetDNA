"""Shared helpers for the pair-feature tests (loop 8)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from tests.owner import import_owner_module
from tests.transform_helpers import col

ts = import_owner_module("datasetdna.fingerprint.table_sketch")
rs = import_owner_module("datasetdna.fingerprint.row_sketch")
cm = import_owner_module("datasetdna.align.column_matcher")

DIRECTIONAL = (
    "containment_wmean",
    "containment_min",
    "containment_max",
    "value_cover",
    "share_exact",
    "share_rounded",
    "share_binned",
    "share_recoded",
    "share_scaled",
    "share_new",
    "share_dropped",
    "score_wmean",
    "row_containment",
    "row_ratio",
    "col_ratio",
    "distinct_ratio_wmean",
    "null_gap_wmean",
    "decimal_loss_wmean",
    "name_match",
)
DIFFS = (
    "containment_wmean",
    "value_cover",
    "share_new",
    "share_dropped",
    "row_containment",
    "row_ratio",
    "distinct_ratio_wmean",
    "decimal_loss_wmean",
)
SYMMETRIC = ("log_rows_min", "log_rows_max", "n_cols_min", "n_cols_max", "name_jaccard")

EXPECTED_NAMES: tuple[str, ...] = (
    *(f"ab_{x}" for x in DIRECTIONAL),
    *(f"ba_{x}" for x in DIRECTIONAL),
    *(f"diff_{x}" for x in DIFFS),
    *SYMMETRIC,
)

GROUP_OF_DIRECTIONAL = {
    "containment_wmean": "value",
    "containment_min": "value",
    "containment_max": "value",
    "value_cover": "value",
    "share_exact": "alignment",
    "share_rounded": "alignment",
    "share_binned": "alignment",
    "share_recoded": "alignment",
    "share_scaled": "alignment",
    "share_new": "alignment",
    "share_dropped": "alignment",
    "score_wmean": "alignment",
    "row_containment": "rows",
    "row_ratio": "shape",
    "col_ratio": "shape",
    "distinct_ratio_wmean": "shape",
    "null_gap_wmean": "shape",
    "decimal_loss_wmean": "shape",
    "name_match": "names",
}
EXPECTED_GROUPS: dict[str, str] = {
    **{f"ab_{x}": g for x, g in GROUP_OF_DIRECTIONAL.items()},
    **{f"ba_{x}": g for x, g in GROUP_OF_DIRECTIONAL.items()},
    **{f"diff_{x}": GROUP_OF_DIRECTIONAL[x] for x in DIFFS},
    "log_rows_min": "shape",
    "log_rows_max": "shape",
    "n_cols_min": "shape",
    "n_cols_max": "shape",
    "name_jaccard": "names",
}


def named(name: str, hashes: Sequence[int], **kwargs: Any) -> Any:
    """A numeric column sketch without quantiles, so only shared values can pair it."""
    kwargs.setdefault("quantiles", None)
    return col(hashes, name=name, **kwargs)


def rows(columns: Sequence[str], records: Sequence[tuple[int, ...]]) -> Any:
    """A row sketch that keeps every record (threshold at the maximum)."""
    return rs.RowSketch(
        sampling=rs.RowSampling.BOTTOM,
        columns=tuple(columns),
        anchor_columns=tuple(columns),
        n_rows=len(records),
        n_scored=len(records),
        threshold=2**64 - 1,
        rows=tuple(
            rs.RowRecord(score=i + 1, exact=tuple(r), coarse=tuple(x + 1 for x in r))
            for i, r in enumerate(records)
        ),
    )


def tbl(*columns: Any, n_rows: int = 1000, row_sketch: Any = None) -> Any:
    return ts.TableSketch(
        n_rows=n_rows,
        columns=tuple(columns),
        dropped=(),
        rows=row_sketch,
        settings=ts.D3,
        k=256,
        max_levels=0,
        max_rows=0,
        over_budget=False,
    )


def aligned(a: Any, b: Any) -> tuple[Any, Any]:
    """(ab, ba): ``ab`` treats a as the parent of b, ``ba`` the other way round."""
    return cm.match_columns(b, a), cm.match_columns(a, b)


def rename(table: Any, mapping: dict[str, str]) -> Any:
    return dataclasses.replace(
        table, columns=tuple(dataclasses.replace(c, name=mapping[c.name]) for c in table.columns)
    )
