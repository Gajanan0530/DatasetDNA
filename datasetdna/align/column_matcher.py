"""Line up a child table's columns with a suspect parent's.

Contract: docs/contracts/column_matcher.md (v1.0).

Design choices (D-035):
1. The pair score is the loop 6 (``transforms.py``) score, weighted by how
   strong its evidence is: value evidence (exact, rounded, binned) keeps its
   full score, while shape-only and count-only evidence (scaled, recoded) is
   discounted by 0.8. This only tilts the contest towards value evidence; it
   does not decide it outright. A weak value match can still lose to a
   strong shape lookalike (a 0.7 exact match scores 0.7, below a 1.0 scaled
   match's weighted 0.8).
2. The one-to-one assignment is solved exactly with
   ``scipy.optimize.linear_sum_assignment`` rather than a greedy or
   hand-written Hungarian algorithm: greedy can lock in a good pair that
   blocks two better ones (see the brief's worked example), and a
   hand-rolled solver is easy to get subtly wrong for little benefit over a
   well-tested library one.

The module reads sketches only. A column name never changes a score or a
match; names only break ties between columns whose sketches are otherwise
identical, and they order the output.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from scipy.optimize import linear_sum_assignment

from datasetdna.align.transforms import TransformKind, detect_transform

if TYPE_CHECKING:
    from collections.abc import Mapping

    from datasetdna.align.transforms import TransformResult
    from datasetdna.fingerprint.column_sketch import ColumnSketch
    from datasetdna.fingerprint.table_sketch import TableSketch


MATCH_FLOOR = 0.5
EVIDENCE_WEIGHT: Mapping[TransformKind, float] = {
    TransformKind.EXACT: 1.0,
    TransformKind.ROUNDED: 1.0,
    TransformKind.BINNED: 1.0,
    TransformKind.RECODED: 0.8,
    TransformKind.SCALED: 0.8,
}


@dataclasses.dataclass(frozen=True)
class ColumnPair:
    child: str
    parent: str
    score: float
    transform: TransformResult


@dataclasses.dataclass(frozen=True)
class Alignment:
    pairs: tuple[ColumnPair, ...]
    new: tuple[str, ...]
    dropped: tuple[str, ...]


def pair_score(child: ColumnSketch, parent: ColumnSketch) -> tuple[float, TransformResult]:
    res = detect_transform(child, parent)
    if res.kind == TransformKind.UNKNOWN:
        return (0.0, res)
    return (res.score * EVIDENCE_WEIGHT[res.kind], res)


def _content_key(column: ColumnSketch) -> tuple[str, str]:
    """Sort key that is the same for any two columns with identical sketches
    apart from their name; the name is appended only to break that tie.
    """
    return (repr(dataclasses.replace(column, name="")), column.name)


def _canonical_order(columns: tuple[ColumnSketch, ...]) -> list[ColumnSketch]:
    names = [c.name for c in columns]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate column name(s) in table: {names!r}")
    return sorted(columns, key=_content_key)


def match_columns(
    child: TableSketch,
    parent: TableSketch,
    *,
    floor: float = MATCH_FLOOR,
) -> Alignment:
    if not (0 < floor <= 1):
        raise ValueError(f"floor must satisfy 0 < floor <= 1, got {floor!r}")

    child_cols = _canonical_order(child.columns)
    parent_cols = _canonical_order(parent.columns)
    n, m = len(child_cols), len(parent_cols)

    if n == 0 or m == 0:
        return Alignment(
            pairs=(),
            new=tuple(sorted(c.name for c in child_cols)),
            dropped=tuple(sorted(p.name for p in parent_cols)),
        )

    scores: list[list[float]] = []
    results: list[list[TransformResult]] = []
    for c in child_cols:
        row = [pair_score(c, p) for p in parent_cols]
        scores.append([s if s >= floor else 0.0 for s, _ in row])
        results.append([res for _, res in row])

    row_ind, col_ind = linear_sum_assignment(scores, maximize=True)

    pairs: list[ColumnPair] = []
    matched_children: set[int] = set()
    matched_parents: set[int] = set()
    for raw_i, raw_j in zip(row_ind, col_ind, strict=True):
        i, j = int(raw_i), int(raw_j)
        s = scores[i][j]
        if s > 0.0:
            pairs.append(
                ColumnPair(
                    child=child_cols[i].name,
                    parent=parent_cols[j].name,
                    score=s,
                    transform=results[i][j],
                )
            )
            matched_children.add(i)
            matched_parents.add(j)

    pairs.sort(key=lambda p: p.child)
    new = tuple(sorted(c.name for i, c in enumerate(child_cols) if i not in matched_children))
    dropped = tuple(sorted(p.name for j, p in enumerate(parent_cols) if j not in matched_parents))
    return Alignment(pairs=tuple(pairs), new=new, dropped=dropped)
