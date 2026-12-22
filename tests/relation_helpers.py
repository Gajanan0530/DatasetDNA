"""Synthetic feature rows for the relation and direction model tests (loops 9, 10)."""

from __future__ import annotations

import numpy as np

from tests.owner import import_owner_module

pf = import_owner_module("datasetdna.features.pair_features")

NAMES: tuple[str, ...] = tuple(pf.FEATURE_NAMES)
COL = {name: i for i, name in enumerate(NAMES)}
WIDTH = len(NAMES)


def synthetic(
    n_per_edge: int = 40, seed: int = 0
) -> tuple[np.ndarray, list[str], list[frozenset[str]]]:
    """Separable rows in recipe orientation (parent first), with edges and labels.

    PARENT_OF: high value overlap; the child is smaller (row ratio < 1).
    SIBLING: medium overlap, similar size. UNRELATED: no overlap.
    Labels follow simple feature rules, so a model can learn them.
    """
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    edge: list[str] = []
    labels: list[frozenset[str]] = []
    for kind in ("PARENT_OF", "SIBLING", "UNRELATED"):
        for _ in range(n_per_edge):
            x = rng.normal(0.0, 0.05, WIDTH)
            if kind == "PARENT_OF":
                ab, ba = rng.uniform(0.85, 1.0), rng.uniform(0.4, 0.7)
                ratio = rng.uniform(0.2, 0.9)
            elif kind == "SIBLING":
                ab = ba = rng.uniform(0.45, 0.6)
                ratio = rng.uniform(0.9, 1.1)
            else:
                ab = ba = rng.uniform(0.0, 0.1)
                ratio = rng.uniform(0.2, 5.0)
            x[COL["ab_containment_wmean"]] = ab
            x[COL["ba_containment_wmean"]] = ba
            x[COL["diff_containment_wmean"]] = ab - ba
            x[COL["ab_row_ratio"]] = ratio
            x[COL["ba_row_ratio"]] = 1 / ratio
            x[COL["diff_row_ratio"]] = ratio - 1 / ratio
            lab: set[str] = set()
            if kind == "PARENT_OF":
                rounded = rng.random() < 0.5
                x[COL["ab_share_rounded"]] = 0.6 if rounded else 0.0
                if rounded:
                    lab.add("NUMERIC_TRANSFORM")
                if ratio < 0.95:
                    lab.add("ROW_SUBSET")
            x[COL["ab_row_containment"]] = np.nan if rng.random() < 0.3 else ab
            rows.append(x)
            edge.append(kind)
            labels.append(frozenset(lab))
    return np.vstack(rows), edge, labels
