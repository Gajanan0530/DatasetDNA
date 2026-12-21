"""Phase 3 experiment: column matching and transform detection on true pairs.

Reads the corpus built by `eval/phase3_corpus.py` (train+val only). For every
PARENT_OF pair with a saved truth, the owner's `match_columns(child, parent)` is
run on the two stored sketches, and its output is compared with the recipe truth:

- partner accuracy: for child columns that truly have a parent column, how often the
  matcher picks that column (wrong partner and "new" are both misses);
- new-column detection: child columns with no parent (truth "new"), how often the
  matcher calls them new;
- dropped-column detection: precision and recall of the matcher's dropped list;
- a confusion matrix of truth kind (rows) against the detected kind (columns), over
  child columns whose partner was found correctly, plus how often a found partner's
  parameter (rounding step, number of bins) equals the truth;
- the same partner accuracy with the child's hidden-name copy, mapped back.

Results go to `results/phase3_transform_detection.json`, aggregates only: no table
names, column names or values.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from benchmark.recipes import PairRecipe
from datasetdna.align.column_matcher import Alignment, match_columns
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import write_result
from eval import phase3_corpus as pc

log = get_logger(__name__)
PROGRESS_EVERY = 200

RESULT_NAME = "phase3_transform_detection"
NEW = "new"
DETECTED_ORDER = ("exact", "rounded", "binned", "recoded", "scaled", "unknown", NEW)
REL_TOL = 1e-6


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _same(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and math.isclose(a, b, rel_tol=REL_TOL)


def compare(
    alignment: Alignment, truth: Mapping[str, Any], rename: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """One record per child column of the truth, with what the matcher said.

    ``rename`` maps the names the matcher saw back to the truth's names (hidden copy).
    """
    back = dict(rename or {})
    found = {back.get(p.child, p.child): p for p in alignment.pairs}
    records = []
    for ccol, t in sorted(truth["columns"].items()):
        pair = found.get(ccol)
        detected = pair.transform.kind.value if pair is not None else NEW
        params_ok: bool | None = None
        if pair is not None and t["kind"] == "rounded" and t["params"]:
            params_ok = _same(pair.transform.step, t["params"][0].get("step"))
        elif pair is not None and t["kind"] == "binned" and t["params"]:
            nb = t["params"][0].get("n_bins")
            params_ok = pair.transform.n_bins is not None and nb is not None
            params_ok = params_ok and int(pair.transform.n_bins or 0) == int(nb or 0)
        records.append(
            {
                "truth_kind": t["kind"],
                "has_parent": t["parent"] is not None,
                "partner_ok": (pair.parent if pair else None) == t["parent"],
                "detected": detected,
                "params_ok": params_ok,
            }
        )
    return records


def dropped_counts(alignment: Alignment, truth: Mapping[str, Any]) -> tuple[int, int, int]:
    """(true positives, predicted, actual) for the dropped-column list."""
    pred, actual = set(alignment.dropped), set(truth["dropped"])
    return len(pred & actual), len(pred), len(actual)


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    with_parent = [r for r in records if r["has_parent"]]
    new_truth = [r for r in records if r["truth_kind"] == NEW]
    by_kind: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in with_parent:
        by_kind[r["truth_kind"]].append(r)
    confusion: dict[str, dict[str, int]] = {}
    for kind, rs in sorted(by_kind.items()):
        counts = Counter(r["detected"] for r in rs if r["partner_ok"])
        confusion[kind] = {d: counts.get(d, 0) for d in DETECTED_ORDER if counts.get(d, 0)}
    params = [r["params_ok"] for r in with_parent if r["partner_ok"] and r["params_ok"] is not None]
    return {
        "n_child_columns": len(records),
        "partner_accuracy": {
            "all": _ratio(sum(r["partner_ok"] for r in with_parent), len(with_parent)),
            "n": len(with_parent),
            "by_truth_kind": {
                k: {"n": len(rs), "accuracy": _ratio(sum(r["partner_ok"] for r in rs), len(rs))}
                for k, rs in sorted(by_kind.items())
            },
        },
        "new_column_recall": {
            "n": len(new_truth),
            "recall": _ratio(sum(r["detected"] == NEW for r in new_truth), len(new_truth)),
        },
        "ambiguous_truth_columns": sum(r["truth_kind"] == "ambiguous" for r in records),
        "kind_confusion_given_right_partner": confusion,
        "parameter_match_given_right_partner": {
            "n": len(params),
            "share": _ratio(sum(bool(p) for p in params), len(params)),
        },
    }


def macro_partner_accuracy(by_base: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Partner accuracy averaged over base datasets, so one wide base does not dominate."""
    accs = []
    for recs in by_base.values():
        with_parent = [r for r in recs if r["has_parent"]]
        if with_parent:
            accs.append(sum(r["partner_ok"] for r in with_parent) / len(with_parent))
    accs.sort()
    return {
        "n_bases": len(accs),
        "mean": round(sum(accs) / len(accs), 4) if accs else None,
        "min": round(accs[0], 4) if accs else None,
    }


def evaluate(
    store: SketchStore,
    pairs: Sequence[PairRecipe],
    truths: Mapping[str, Mapping[str, Any]],
    failed: Collection[str] = (),
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    hidden_records: list[dict[str, Any]] = []
    by_pair_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tp = n_pred = n_actual = 0
    pairs_exact = n_pairs = 0
    secs: list[float] = []
    missing: list[str] = []  # base ids of pairs whose sketches are not in the store
    for i, pair in enumerate(pairs, 1):
        if i % PROGRESS_EVERY == 0:
            log.info("progress", extra={"pairs_seen": i, "of": len(pairs)})
        if pair.edge != "PARENT_OF" or pair.pair_id in failed:
            continue
        a, b = pair.a.key(), pair.b.key()
        if pair.pair_id not in truths or a not in store or b not in store:
            missing.append(pair.a.base_id)
            continue
        truth = truths[pair.pair_id]
        parent, child = store.get(a), store.get(b)
        t0 = time.perf_counter()
        alignment = match_columns(child, parent)
        secs.append(time.perf_counter() - t0)
        recs = compare(alignment, truth)
        records.extend(recs)
        by_pair_kind[pair.kind].extend(recs)
        by_base[pair.a.base_id].extend(recs)
        d = dropped_counts(alignment, truth)
        tp, n_pred, n_actual = tp + d[0], n_pred + d[1], n_actual + d[2]
        n_pairs += 1
        pairs_exact += all(r["partner_ok"] for r in recs) and d[0] == d[1] == d[2]
        hidden_id = b + pc.HIDDEN_SUFFIX
        if hidden_id in store:
            names = pc.name_map(store.meta(hidden_id))
            back = {h: c for c, h in names.items()}
            hidden_records.extend(compare(match_columns(store.get(hidden_id), parent), truth, back))
    secs.sort()
    return {
        "n_pairs": n_pairs,
        "pairs_skipped_no_sketch": {"n_pairs": len(missing), "n_bases": len(set(missing))},
        "share_pairs_fully_right": _ratio(pairs_exact, n_pairs),
        "overall": summarize(records),
        "by_pair_kind": {k: summarize(v) for k, v in sorted(by_pair_kind.items())},
        "partner_accuracy_mean_over_bases": macro_partner_accuracy(by_base),
        "dropped_columns": {
            "precision": _ratio(tp, n_pred),
            "recall": _ratio(tp, n_actual),
            "n_actual": n_actual,
        },
        "hidden_names": summarize(hidden_records),
        "timing_seconds": {
            "match_median": round(secs[len(secs) // 2], 5) if secs else None,
            "match_p95": round(secs[int(0.95 * (len(secs) - 1))], 5) if secs else None,
        },
    }


def run() -> dict[str, Any]:
    with SketchStore(pc.store_path()) as store:
        result = evaluate(store, pc.load_pairs(), pc.load_truths(), set(pc.load_failed()))
    return {"corpus": pc.corpus_summary(), "splits": list(pc.SPLITS_USED), **result}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    result = run()
    if args.no_write:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result))


if __name__ == "__main__":
    main()
