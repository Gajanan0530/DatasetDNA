"""From stored sketches to the model's pair verdicts: the input of `graph/builder.py`.

1. **Candidates:** each table's top ``k`` suspects from the owner's LSH index
   (`datasetdna/index/lsh.py`, via `SketchStore.build_index`). Pairs are unordered and
   listed once, as ``(a, b)`` with ``a < b``.
2. **Features:** the owner's `pair_features`, with column matches in both directions.
3. **Verdicts:** the frozen model (`models/train.py`), one `Edge` per pair, scored in
   the ``(a, b)`` orientation. Evidence sentences (`models/evidence.py`) are added for
   pairs at or above ``evidence_min``; they hold aggregate feature values only.

The same steps run in Phase 6 (`eval/phase6_real_families.py`); this is the library
version the crawler (Phase 8) and the API (Phase 9) call.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from datasetdna.align.column_matcher import match_columns
from datasetdna.features.pair_features import FEATURE_NAMES, pair_features
from datasetdna.fingerprint.table_sketch import TableSketch
from datasetdna.graph.schema import Edge, Node
from datasetdna.index.store import MetaValue, SketchStore
from datasetdna.models import evidence as ev
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES, LABELS

K = 10
LABEL_MIN = 0.5
EVIDENCE_MIN = 0.5

Pair = tuple[str, str]


def pair_key(a: str, b: str) -> Pair:
    if a == b:
        raise ValueError(f"a pair needs two different tables, got {a!r} twice")
    return (a, b) if a < b else (b, a)


def candidate_pairs(store: SketchStore, k: int = K) -> list[Pair]:
    """Every unordered pair where one table is among the other's top ``k`` suspects."""
    index = store.build_index()
    pairs = {
        pair_key(tid, s.table_id)
        for tid, sk in store.items()
        for s in index.query(sk, limit=k, exclude={tid})
    }
    return sorted(pairs)


def feature_row(a: TableSketch, b: TableSketch) -> list[float]:
    feats = pair_features(a, b, match_columns(b, a), match_columns(a, b))
    if tuple(feats) != tuple(FEATURE_NAMES):
        raise RuntimeError("pair_features returned names out of FEATURE_NAMES order")
    return [float(v) for v in feats.values()]


def feature_matrix(sketches: Mapping[str, TableSketch], pairs: Sequence[Pair]) -> np.ndarray:
    rows = [feature_row(sketches[a], sketches[b]) for a, b in pairs]
    return np.asarray(rows, dtype=np.float64).reshape(len(pairs), len(FEATURE_NAMES))


def edges_from_features(
    bundle: tr.Bundle,
    pairs: Sequence[Pair],
    x: np.ndarray,
    *,
    evidence_min: float = EVIDENCE_MIN,
    label_min: float = LABEL_MIN,
) -> list[Edge]:
    """One `Edge` per row of ``x`` (FEATURE_NAMES order), in the pairs' orientation."""
    if len(pairs) != x.shape[0]:
        raise ValueError(f"{len(pairs)} pairs but {x.shape[0]} feature rows")
    if not pairs:
        return []
    pred = tr.predict(bundle, x)
    explain_rows = [i for i in range(len(pairs)) if pred.p_related[i] >= evidence_min]
    texts: dict[int, tuple[str, ...]] = {}
    if explain_rows:
        for i, e in zip(explain_rows, ev.explain(bundle, x[explain_rows]), strict=True):
            texts[i] = tuple(r.text for r in e.related_for + e.direction_for)
    out = []
    for i, (a, b) in enumerate(pairs):
        edge_type = EDGE_TYPES[int(np.argmax(pred.p_edge[i]))]
        labels = (
            tuple(lab for j, lab in enumerate(LABELS) if pred.p_labels[i, j] >= label_min)
            if edge_type == "PARENT_OF"
            else ()
        )
        out.append(
            Edge.model_validate(
                {
                    "a": a,
                    "b": b,
                    "p_related": float(pred.p_related[i]),
                    "edge_type": edge_type,
                    "direction": pred.direction[i],
                    "p_direction": float(pred.p_direction[i]),
                    "labels": labels,
                    "evidence": texts.get(i, ()),
                }
            )
        )
    return out


def score_edges(
    bundle: tr.Bundle,
    sketches: Mapping[str, TableSketch],
    pairs: Sequence[Pair],
    *,
    evidence_min: float = EVIDENCE_MIN,
) -> list[Edge]:
    """Features and verdicts for ``pairs`` (each ``(a, b)``; both ids in ``sketches``)."""
    return edges_from_features(
        bundle, pairs, feature_matrix(sketches, pairs), evidence_min=evidence_min
    )


def _int(v: MetaValue | None) -> int | None:
    return None if v is None or isinstance(v, bool) else int(v)


def node_from_meta(table_id: str, meta: Mapping[str, MetaValue]) -> Node:
    """A `Node` from a sketch's stored metadata; unknown keys are ignored."""
    date = meta.get("upload_date")
    return Node(
        id=table_id,
        hub=str(meta.get("hub", "")),
        name=str(meta.get("name", "")),
        n_rows=_int(meta.get("n_rows")),
        n_cols=_int(meta.get("n_cols")),
        upload_date=dt.date.fromisoformat(str(date)[:10]) if date else None,
    )


def nodes_from_store(store: SketchStore, ids: Iterable[str] | None = None) -> list[Node]:
    chosen = store.ids() if ids is None else ids
    return [node_from_meta(t, store.meta(t)) for t in sorted(chosen)]
