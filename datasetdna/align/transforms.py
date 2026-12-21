"""Per-column transform detectors: exact / rounded / scaled / binned / recoded.

Contract: docs/contracts/transforms.md (v1.0).

Design choices (D-034):
1. Every detector returns an independent score in [0, 1], computed from
   sketches only; ``detect_transform`` runs all five and takes the best,
   rather than checking rules in a fixed order and stopping at the first
   hit. A fixed-order scheme would let the order decide ties and would hide
   a later, better-fitting rule behind an earlier threshold; scoring
   everything keeps the decision explainable and gives Phase 4 a feature
   vector (every detector's score) instead of just a label.
2. Noise is not a separate outcome, and no detector special-cases "is this
   noise". Added noise instead falls through the existing gates: small
   noise fits a line so close to child = parent that the near-identity
   rule zeroes out ``score_scaled``; larger noise perturbs enough values
   that ``child.n_distinct`` exceeds ``parent.n_distinct``, which also
   zeroes ``score_scaled``; and the rounding fallback never applies
   because noise does not reduce the number of decimals. With every
   detector at 0, the result is ``UNKNOWN``. This is a consequence of the
   gates, not a guarantee: strong noise on a parent whose values are all
   distinct (so ``child.n_distinct`` stays within ``parent.n_distinct``)
   could still clear the near-identity gate and score as ``SCALED``.

The module reads sketches only, never raw values, and never reads column
names: every detector takes ``ColumnSketch``/``ValueSketch`` objects and
never looks at ``.name``.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import TYPE_CHECKING

from datasetdna.canonical.types import ColumnKind
from datasetdna.fingerprint.column_sketch import estimate_containment

if TYPE_CHECKING:
    from collections.abc import Mapping

    from datasetdna.fingerprint.column_sketch import ColumnSketch, ValueSketch


class TransformKind(StrEnum):
    EXACT = "exact"
    ROUNDED = "rounded"
    SCALED = "scaled"
    BINNED = "binned"
    RECODED = "recoded"
    UNKNOWN = "unknown"


SCORE_FLOOR = 0.5
ROUND_TOL = 0.1
ROUND_FIT_TOL = 0.1
IDENTITY_TOL = 0.01
MAX_BINS = 50
DETECTORS: tuple[TransformKind, ...] = (
    TransformKind.EXACT,
    TransformKind.ROUNDED,
    TransformKind.BINNED,
    TransformKind.RECODED,
    TransformKind.SCALED,
)


@dataclasses.dataclass(frozen=True)
class TransformResult:
    kind: TransformKind
    score: float
    scores: Mapping[TransformKind, float]
    step: float | None = None
    factor: float | None = None
    offset: float | None = None
    n_bins: int | None = None


# --------------------------------------------------------------------------- shared helpers


def containment(child: ValueSketch, parent: ValueSketch) -> float:
    """The estimated share of ``child``'s distinct values found in ``parent``."""
    if child.method != parent.method:
        raise ValueError(
            f"containment needs sketches of the same method, got "
            f"{child.method!r} vs {parent.method!r}"
        )
    if child.k > parent.k:
        child = dataclasses.replace(child, values=child.values[: parent.k], k=parent.k)
    elif parent.k > child.k:
        parent = dataclasses.replace(parent, values=parent.values[: child.k], k=child.k)
    return estimate_containment(child, parent)


def quantile_fit(
    child_q: tuple[float, ...] | None,
    parent_q: tuple[float, ...] | None,
) -> tuple[float, float, float] | None:
    """Least-squares line through (parent_q[i], child_q[i]). Returns (a, b, r2)."""
    if child_q is None or parent_q is None:
        return None
    n = len(child_q)
    if n == 0 or len(parent_q) != n:
        return None

    p_bar = sum(parent_q) / n
    c_bar = sum(child_q) / n
    sxx = sum((p - p_bar) ** 2 for p in parent_q)
    syy = sum((c - c_bar) ** 2 for c in child_q)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((p - p_bar) * (c - c_bar) for p, c in zip(parent_q, child_q, strict=True))

    a = sxy / sxx
    b = c_bar - a * p_bar
    r2 = min(1.0, max(0.0, (sxy * sxy) / (sxx * syy)))
    return (a, b, r2)


def _null_agreement(child: ColumnSketch, parent: ColumnSketch) -> float:
    return 1.0 - abs(child.null_rate - parent.null_rate)


def _is_numeric(column: ColumnSketch) -> bool:
    return column.kind == ColumnKind.NUMERIC


# --------------------------------------------------------------------------- detectors


def score_exact(child: ColumnSketch, parent: ColumnSketch) -> float:
    if child.exact.n_distinct == 0 or parent.exact.n_distinct == 0:
        return 0.0
    return containment(child.exact, parent.exact)


def score_rounded(child: ColumnSketch, parent: ColumnSketch) -> tuple[float, float | None]:
    if not (_is_numeric(child) and _is_numeric(parent)):
        return (0.0, None)

    c_exact = score_exact(child, parent)
    null_agreement = _null_agreement(child, parent)

    if parent.rounded:
        level_scores = [(step, containment(child.exact, vs)) for step, vs in parent.rounded]
        c_max = max(c_s for _, c_s in level_scores)
        if c_max - c_exact > 0:
            threshold = c_max - ROUND_TOL
            step = max(step for step, c_s in level_scores if c_s >= threshold)
            return ((c_max - c_exact) * null_agreement, step)

    if (
        child.decimals is not None
        and parent.decimals is not None
        and child.decimals < parent.decimals
    ):
        parent_q = parent.quantiles
        fit = quantile_fit(child.quantiles, parent_q)
        if fit is not None and parent_q is not None:
            a, b, r2 = fit
            spread = parent_q[-1] - parent_q[0]
            if abs(a - 1) <= ROUND_FIT_TOL and abs(b) <= ROUND_FIT_TOL * spread:
                return (r2 * (1 - c_exact) * null_agreement, None)

    return (0.0, None)


def score_scaled(
    child: ColumnSketch, parent: ColumnSketch
) -> tuple[float, float | None, float | None]:
    if not (_is_numeric(child) and _is_numeric(parent)):
        return (0.0, None, None)
    if child.n_distinct > parent.n_distinct:
        return (0.0, None, None)

    parent_q = parent.quantiles
    fit = quantile_fit(child.quantiles, parent_q)
    if fit is None or parent_q is None:
        return (0.0, None, None)
    a, b, r2 = fit
    spread = parent_q[-1] - parent_q[0]
    near_identity = abs(a - 1) <= IDENTITY_TOL and abs(b) <= IDENTITY_TOL * spread
    if near_identity:
        return (0.0, None, None)

    c_exact = score_exact(child, parent)
    score = r2 * (1 - c_exact) * _null_agreement(child, parent)
    return (score, a, b)


def score_binned(child: ColumnSketch, parent: ColumnSketch) -> tuple[float, int | None]:
    if not (_is_numeric(child) and _is_numeric(parent)):
        return (0.0, None)
    if child.decimals != 0:
        return (0.0, None)
    if not (2 <= child.n_distinct <= MAX_BINS):
        return (0.0, None)
    if parent.n_distinct < 2 * child.n_distinct:
        return (0.0, None)
    q = child.quantiles
    if not q or min(q) < 0 or max(q) > child.n_distinct - 1:
        return (0.0, None)

    c_exact = score_exact(child, parent)
    score = (1 - c_exact) * _null_agreement(child, parent)
    return (score, child.n_distinct)


def score_recoded(child: ColumnSketch, parent: ColumnSketch) -> float:
    if parent.kind not in (ColumnKind.CATEGORICAL, ColumnKind.TEXT, ColumnKind.BOOLEAN):
        return 0.0
    if parent.n_distinct < 2:
        return 0.0
    if not (1 <= child.n_distinct <= parent.n_distinct):
        return 0.0

    c_exact = score_exact(child, parent)
    return (1 - c_exact) * (child.n_distinct / parent.n_distinct) * _null_agreement(child, parent)


# --------------------------------------------------------------------------- detect_transform


def detect_transform(
    child: ColumnSketch,
    parent: ColumnSketch,
    *,
    floor: float = SCORE_FLOOR,
) -> TransformResult:
    if not (0 < floor <= 1):
        raise ValueError(f"floor must satisfy 0 < floor <= 1, got {floor!r}")

    rounded_score, step = score_rounded(child, parent)
    scaled_score, factor, offset = score_scaled(child, parent)
    binned_score, n_bins = score_binned(child, parent)
    scores: dict[TransformKind, float] = {
        TransformKind.EXACT: score_exact(child, parent),
        TransformKind.ROUNDED: rounded_score,
        TransformKind.BINNED: binned_score,
        TransformKind.RECODED: score_recoded(child, parent),
        TransformKind.SCALED: scaled_score,
    }

    best = max(scores.values())
    winner = next(k for k in DETECTORS if scores[k] == best)

    if best < floor:
        return TransformResult(kind=TransformKind.UNKNOWN, score=best, scores=scores)

    return TransformResult(
        kind=winner,
        score=best,
        scores=scores,
        step=step if winner == TransformKind.ROUNDED else None,
        factor=factor if winner == TransformKind.SCALED else None,
        offset=offset if winner == TransformKind.SCALED else None,
        n_bins=n_bins if winner == TransformKind.BINNED else None,
    )
