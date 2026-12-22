"""Turn two table sketches and their column alignments into one named feature row.

Contract: docs/contracts/pair_features.md (v1.0).

Design choices (D-040):
1. Every directional measurement is computed twice, once as if ``a`` were
   the parent (``ba_*``) and once as if ``b`` were (``ab_*``), with key
   differences (``diff_* = ab_* - ba_*``) added explicitly. Most lineage
   clues are lopsided (a child sits inside its parent, not the other way
   round), so the direction itself is a feature, not something a later
   model has to rediscover from a single symmetric number.
2. Per-column summaries are weighted by ``log1p(n_distinct)``, so a
   two-value column counts for much less than a ten-thousand-value one.
3. A feature that cannot be computed is ``NaN``, never a sentinel: "unknown"
   and "zero" mean different things, and the downstream models (XGBoost)
   treat missing values natively.

The module reads sketches and alignments only. No raw values, no dataset
names, no dates. Only the ``names`` group reads a column's ``.name``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from datasetdna.align.transforms import TransformKind, containment
from datasetdna.fingerprint.row_sketch import estimate_row_containment

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    from datasetdna.align.column_matcher import Alignment, ColumnPair
    from datasetdna.fingerprint.column_sketch import ColumnSketch
    from datasetdna.fingerprint.table_sketch import TableSketch

NAN = float("nan")

GROUPS: tuple[str, ...] = ("value", "alignment", "rows", "shape", "names")

VALUE_KINDS: frozenset[TransformKind] = frozenset(
    {TransformKind.EXACT, TransformKind.ROUNDED, TransformKind.BINNED}
)

_DIRECTIONAL: tuple[tuple[str, str], ...] = (
    ("containment_wmean", "value"),
    ("containment_min", "value"),
    ("containment_max", "value"),
    ("value_cover", "value"),
    ("share_exact", "alignment"),
    ("share_rounded", "alignment"),
    ("share_binned", "alignment"),
    ("share_recoded", "alignment"),
    ("share_scaled", "alignment"),
    ("share_new", "alignment"),
    ("share_dropped", "alignment"),
    ("score_wmean", "alignment"),
    ("row_containment", "rows"),
    ("row_ratio", "shape"),
    ("col_ratio", "shape"),
    ("distinct_ratio_wmean", "shape"),
    ("null_gap_wmean", "shape"),
    ("decimal_loss_wmean", "shape"),
    ("name_match", "names"),
)
_DIFFS: tuple[str, ...] = (
    "containment_wmean",
    "value_cover",
    "share_new",
    "share_dropped",
    "row_containment",
    "row_ratio",
    "distinct_ratio_wmean",
    "decimal_loss_wmean",
)
_SYMMETRIC: tuple[tuple[str, str], ...] = (
    ("log_rows_min", "shape"),
    ("log_rows_max", "shape"),
    ("n_cols_min", "shape"),
    ("n_cols_max", "shape"),
    ("name_jaccard", "names"),
)
_DIFF_GROUP: Mapping[str, str] = {x: g for x, g in _DIRECTIONAL}

FEATURE_NAMES: tuple[str, ...] = (
    *(f"ab_{x}" for x, _ in _DIRECTIONAL),
    *(f"ba_{x}" for x, _ in _DIRECTIONAL),
    *(f"diff_{x}" for x in _DIFFS),
    *(name for name, _ in _SYMMETRIC),
)
FEATURE_GROUPS: Mapping[str, str] = {
    **{f"ab_{x}": g for x, g in _DIRECTIONAL},
    **{f"ba_{x}": g for x, g in _DIRECTIONAL},
    **{f"diff_{x}": _DIFF_GROUP[x] for x in _DIFFS},
    **{name: g for name, g in _SYMMETRIC},
}


def _weight(col: ColumnSketch) -> float:
    return math.log1p(col.n_distinct)


def _wmean(items: list[tuple[float, float]]) -> float:
    """Weighted mean of (value, weight) pairs; NaN if empty or zero total weight."""
    if not items:
        return NAN
    total_w = sum(w for _, w in items)
    if total_w == 0:
        return NAN
    return sum(v * w for v, w in items) / total_w


def _plain_min_max(values: list[float]) -> tuple[float, float]:
    if not values:
        return NAN, NAN
    return min(values), max(values)


def _weighted_share(
    numerator_names: Collection[str],
    weights: Mapping[str, float],
    denom_names: Iterable[str],
) -> float:
    denom_names = list(denom_names)
    total = sum(weights[n] for n in denom_names)
    if total == 0:
        return NAN
    numer = sum(weights[n] for n in denom_names if n in numerator_names)
    return numer / total


def _validate_alignment(al: Alignment, child_names: set[str], parent_names: set[str]) -> None:
    for pair in al.pairs:
        if pair.child not in child_names:
            raise ValueError(f"{pair.child!r} (pair child) is not a column of the child table")
        if pair.parent not in parent_names:
            raise ValueError(f"{pair.parent!r} (pair parent) is not a column of the parent table")
    for name in al.new:
        if name not in child_names:
            raise ValueError(f"{name!r} (new) is not a column of the child table")
    for name in al.dropped:
        if name not in parent_names:
            raise ValueError(f"{name!r} (dropped) is not a column of the parent table")


def _row_containment(
    child: TableSketch,
    parent: TableSketch,
    al: Alignment,
) -> float:
    if child.rows is None or parent.rows is None:
        return NAN
    if not child.rows.rows or not parent.rows.rows:
        return NAN
    child_row_cols = set(child.rows.columns)
    parent_row_cols = set(parent.rows.columns)
    column_map = {
        pair.child: pair.parent
        for pair in al.pairs
        if pair.child in child_row_cols and pair.parent in parent_row_cols
    }
    if not column_map:
        return NAN
    shared_threshold = min(child.rows.threshold, parent.rows.threshold)
    child_has_comparable = any(r.score <= shared_threshold for r in child.rows.rows)
    parent_has_comparable = any(r.score <= shared_threshold for r in parent.rows.rows)
    if not child_has_comparable or not parent_has_comparable:
        # No row on one side falls within the region both sketches actually
        # cover: "no comparable rows" is not the same claim as "no rows in
        # common".
        return NAN
    coarse = {
        pair.child
        for pair in al.pairs
        if pair.child in column_map and pair.transform.kind == TransformKind.ROUNDED
    }
    return estimate_row_containment(child.rows, parent.rows, column_map, coarse=coarse)


def _decimal_loss_items(
    pairs: tuple[ColumnPair, ...],
    child_cols: Mapping[str, ColumnSketch],
    parent_cols: Mapping[str, ColumnSketch],
    child_weight: Mapping[str, float],
) -> list[tuple[float, float]]:
    items: list[tuple[float, float]] = []
    for p in pairs:
        c_decimals = child_cols[p.child].decimals
        p_decimals = parent_cols[p.parent].decimals
        if c_decimals is not None and p_decimals is not None:
            items.append((float(p_decimals - c_decimals), child_weight[p.child]))
    return items


def _direction_features(
    child: TableSketch,
    parent: TableSketch,
    al: Alignment,
) -> dict[str, float]:
    child_cols: dict[str, ColumnSketch] = {c.name: c for c in child.columns}
    parent_cols: dict[str, ColumnSketch] = {c.name: c for c in parent.columns}
    child_weight = {name: _weight(c) for name, c in child_cols.items()}
    parent_weight = {name: _weight(c) for name, c in parent_cols.items()}
    all_child_names = sorted(child_cols)
    all_parent_names = sorted(parent_cols)
    pairs: tuple[ColumnPair, ...] = al.pairs

    containments = [
        containment(child_cols[p.child].exact, parent_cols[p.parent].exact) for p in pairs
    ]
    c_min, c_max = _plain_min_max(containments)

    def pair_values(kind: TransformKind | None) -> set[str]:
        if kind is None:
            return {p.child for p in pairs if p.transform.kind in VALUE_KINDS}
        return {p.child for p in pairs if p.transform.kind == kind}

    out: dict[str, float] = {
        "containment_wmean": _wmean(
            [(c, child_weight[p.child]) for c, p in zip(containments, pairs, strict=True)]
        ),
        "containment_min": c_min,
        "containment_max": c_max,
        "value_cover": _weighted_share(pair_values(None), child_weight, all_child_names),
        "share_exact": _weighted_share(
            pair_values(TransformKind.EXACT), child_weight, all_child_names
        ),
        "share_rounded": _weighted_share(
            pair_values(TransformKind.ROUNDED), child_weight, all_child_names
        ),
        "share_binned": _weighted_share(
            pair_values(TransformKind.BINNED), child_weight, all_child_names
        ),
        "share_recoded": _weighted_share(
            pair_values(TransformKind.RECODED), child_weight, all_child_names
        ),
        "share_scaled": _weighted_share(
            pair_values(TransformKind.SCALED), child_weight, all_child_names
        ),
        "share_new": _weighted_share(set(al.new), child_weight, all_child_names),
        "share_dropped": _weighted_share(set(al.dropped), parent_weight, all_parent_names),
        "score_wmean": _wmean([(p.score, child_weight[p.child]) for p in pairs]),
        "row_containment": _row_containment(child, parent, al),
        "row_ratio": NAN if parent.n_rows == 0 else child.n_rows / parent.n_rows,
        "col_ratio": NAN if len(parent.columns) == 0 else len(child.columns) / len(parent.columns),
        "distinct_ratio_wmean": _wmean(
            [
                (
                    child_cols[p.child].n_distinct / parent_cols[p.parent].n_distinct,
                    child_weight[p.child],
                )
                for p in pairs
                if parent_cols[p.parent].n_distinct != 0
            ]
        ),
        "null_gap_wmean": _wmean(
            [
                (
                    child_cols[p.child].null_rate - parent_cols[p.parent].null_rate,
                    child_weight[p.child],
                )
                for p in pairs
            ]
        ),
        "decimal_loss_wmean": _wmean(
            _decimal_loss_items(pairs, child_cols, parent_cols, child_weight)
        ),
        "name_match": _wmean(
            [(1.0 if p.child == p.parent else 0.0, child_weight[p.child]) for p in pairs]
        ),
    }
    return out


def pair_features(a: TableSketch, b: TableSketch, ab: Alignment, ba: Alignment) -> dict[str, float]:
    a_names = {c.name for c in a.columns}
    b_names = {c.name for c in b.columns}
    _validate_alignment(ab, child_names=b_names, parent_names=a_names)
    _validate_alignment(ba, child_names=a_names, parent_names=b_names)

    ab_feats = _direction_features(child=b, parent=a, al=ab)
    ba_feats = _direction_features(child=a, parent=b, al=ba)

    out: dict[str, float] = {}
    for name, _ in _DIRECTIONAL:
        out[f"ab_{name}"] = float(ab_feats[name])
    for name, _ in _DIRECTIONAL:
        out[f"ba_{name}"] = float(ba_feats[name])
    for name in _DIFFS:
        x, y = ab_feats[name], ba_feats[name]
        out[f"diff_{name}"] = NAN if (math.isnan(x) or math.isnan(y)) else x - y

    out["log_rows_min"] = math.log1p(min(a.n_rows, b.n_rows))
    out["log_rows_max"] = math.log1p(max(a.n_rows, b.n_rows))
    out["n_cols_min"] = float(min(len(a.columns), len(b.columns)))
    out["n_cols_max"] = float(max(len(a.columns), len(b.columns)))
    union = a_names | b_names
    out["name_jaccard"] = NAN if not union else len(a_names & b_names) / len(union)

    return {name: out[name] for name in FEATURE_NAMES}
