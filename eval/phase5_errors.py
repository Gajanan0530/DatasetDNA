"""Phase 5: error analysis of the single test run, and the failure gallery.

Reads the pair-level predictions the test run saved (`eval/phase5_test_run.py`, in
gitignored `data/cache/experiments/phase5_test/predictions.json`). Nothing is
re-scored or re-fitted: the predictions are the frozen run's own. A check first
confirms they reproduce the committed `results/phase5_test.json`.

Writes:
- `results/phase5_error_analysis.json`: the test reliability table, mistakes grouped
  by pair kind, by mutation step and by table size, and the most confident mistakes
  with their evidence text;
- `docs/FAILURE_GALLERY.md`, generated from that JSON.

Evidence holds feature names and aggregate values only, never a cell value
(the privacy rule).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.recipes import PairRecipe
from datasetdna.config import REPO_ROOT, load_settings
from datasetdna.features.pair_features import FEATURE_NAMES
from datasetdna.logging import configure_logging
from datasetdna.models import evidence as ev
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES, LABELS
from datasetdna.results import stamp, write_result
from eval import metrics as mt
from eval import phase4_features as f4
from eval import phase4_validation as pv
from eval import phase5_test_corpus as tc
from eval import phase5_test_run as tr5

RESULT_NAME = "phase5_error_analysis"
GALLERY = REPO_ROOT / "docs" / "FAILURE_GALLERY.md"
TOP_N = 5
SIZE_BINS = (
    (0, 1_000, "under 1,000 rows"),
    (1_000, 10_000, "1,000 to 10,000"),
    (10_000, math.inf, "over 10,000"),
)


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def step_names(pair: PairRecipe) -> list[str]:
    names = [s.name for s in pair.b.steps]
    if pair.b.merge_of:
        names.append("merge")
    return names or ["none"]


def size_bin(n_rows: float) -> str:
    for lo, hi, name in SIZE_BINS:
        if lo <= n_rows < hi:
            return name
    raise ValueError(n_rows)


def load_predictions(path: Path | None = None) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads(
        (path or tr5.predictions_path()).read_text(encoding="utf-8")
    )
    return data


def check_matches_result(y: np.ndarray, p: np.ndarray, committed: dict[str, Any]) -> None:
    """The saved predictions must give the committed related F1 and AUC."""
    f1 = mt.binary_scores(y, p >= 0.5).f1
    want = committed["model"]["related"]["f1"]["value"]
    if _r(f1) != want:
        raise RuntimeError(f"predictions give F1 {_r(f1)}, the committed result says {want}")


def group_errors(
    keys: Sequence[str],
    related_wrong: np.ndarray,
    edge_wrong: np.ndarray,
    is_parent: np.ndarray,
    dir_wrong: np.ndarray,
    dir_abstain: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Counts and rates of each kind of mistake, per key."""
    idx: dict[str, list[int]] = defaultdict(list)
    for n, k in enumerate(keys):
        idx[k].append(n)
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(idx):
        i = np.array(idx[k])
        par = i[is_parent[i]]
        decided = par[~dir_abstain[par]]
        out[k] = {
            "n": len(i),
            "related_wrong": int(related_wrong[i].sum()),
            "related_wrong_rate": _r(related_wrong[i].mean()),
            "edge_wrong": int(edge_wrong[i].sum()),
            "edge_wrong_rate": _r(edge_wrong[i].mean()),
            "parent_pairs": len(par),
            "direction_abstained": int(dir_abstain[par].sum()),
            "direction_wrong": int(dir_wrong[decided].sum()),
            "direction_wrong_rate_on_decided": _r(dir_wrong[decided].mean())
            if len(decided)
            else None,
        }
    return out


def case(pair: PairRecipe, pred: dict[str, Any], e: ev.Evidence, why: str) -> dict[str, Any]:
    return {
        "pair_id": pair.pair_id,
        "base": pair.a.base_id,
        "kind": pair.kind,
        "true_edge": pair.edge,
        "true_labels": sorted(pair.labels),
        "steps_to_b": step_names(pair),
        "mistake": why,
        "p_related": _r(pred["p_related"]),
        "predicted_edge": e.edge_type,
        "direction": e.direction,
        "p_a_is_parent": _r(pred["p_a_is_parent"]),
        "evidence": e.summary,
    }


def run() -> dict[str, Any]:
    tc.check_frozen()
    tr5.check_bundle(tr5.bundle_path())
    bundle = tr.load(tr5.bundle_path())
    committed = json.loads(tr5.result_path().read_text(encoding="utf-8"))["result"]
    pairs = tc.load_test_pairs()
    preds = load_predictions()
    if sorted(preds) != [p.pair_id for p in pairs]:
        raise RuntimeError("predictions do not cover exactly the test pairs")

    edge = np.array([p.edge for p in pairs])
    y = edge != "UNRELATED"
    is_parent = edge == "PARENT_OF"
    p_rel = np.array([preds[p.pair_id]["p_related"] for p in pairs])
    check_matches_result(y, p_rel, committed)
    guess = np.array([EDGE_TYPES[int(np.argmax(preds[p.pair_id]["p_edge"]))] for p in pairs])
    direction = np.array([preds[p.pair_id]["direction"] for p in pairs])
    related_wrong = (p_rel >= 0.5) != y
    edge_wrong = guess != edge
    dir_abstain = direction == "UNDETERMINED"
    dir_wrong = direction == "B_IS_PARENT"  # the parent is always listed first

    rows = f4.read_cache(tc.features_dir())
    fs = f4.load_dataset(pairs, tc.features_dir())
    assert len(rows) == len(pairs)
    smaller_rows = np.expm1(fs.x[:, FEATURE_NAMES.index("log_rows_min")])

    kinds = [p.kind for p in pairs]
    by_step: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        for s in set(step_names(p)):
            by_step[s].append(i)
    step_groups = {}
    for s, ix in sorted(by_step.items()):
        sel = np.array(ix)
        g = group_errors(
            [s] * len(sel),
            related_wrong[sel],
            edge_wrong[sel],
            is_parent[sel],
            dir_wrong[sel],
            dir_abstain[sel],
        )
        step_groups[s] = g[s]

    # The most confident mistakes, with evidence.
    def top(mask: np.ndarray, conf: np.ndarray) -> list[int]:
        cand = np.flatnonzero(mask)
        return [int(i) for i in cand[np.argsort(-conf[cand], kind="stable")][:TOP_N]]

    p_dir = np.array([preds[p.pair_id]["p_a_is_parent"] for p in pairs])
    picks = {
        "called related, but unrelated": top(related_wrong & ~y, p_rel),
        "called unrelated, but related": top(related_wrong & y, 1 - p_rel),
        "wrong direction": top(dir_wrong & is_parent, 1 - p_dir),
        "sibling called parent and child": top((edge == "SIBLING") & (guess == "PARENT_OF"), p_rel),
    }
    flat = sorted({i for ix in picks.values() for i in ix})
    evid = dict(zip(flat, ev.explain(bundle, fs.x[flat]), strict=True)) if flat else {}
    gallery = {
        why: [case(pairs[i], preds[pairs[i].pair_id], evid[i], why) for i in ix]
        for why, ix in picks.items()
    }

    label_missed = {
        name: int(
            sum(
                1
                for i, p in enumerate(pairs)
                if is_parent[i] and name in p.labels and preds[p.pair_id]["p_labels"][j] < 0.5
            )
        )
        for j, name in enumerate(LABELS)
    }
    return {
        "source": "results/phase5_test.json predictions (no re-scoring)",
        "n_pairs": len(pairs),
        "totals": {
            "related_wrong": int(related_wrong.sum()),
            "edge_wrong": int(edge_wrong.sum()),
            "direction_wrong": int((dir_wrong & is_parent).sum()),
            "direction_abstained": int((dir_abstain & is_parent).sum()),
        },
        "reliability_related_test": pv.reliability(p_rel, y),
        "by_kind": group_errors(
            kinds, related_wrong, edge_wrong, is_parent, dir_wrong, dir_abstain
        ),
        "by_step_to_b": step_groups,
        "by_smaller_table_size": group_errors(
            [size_bin(float(r)) for r in smaller_rows],
            related_wrong,
            edge_wrong,
            is_parent,
            dir_wrong,
            dir_abstain,
        ),
        "labels_missed_on_parent_pairs": label_missed,
        "most_confident_mistakes": gallery,
    }


# --------------------------------------------------------------------------- gallery


def _table(groups: dict[str, dict[str, Any]], title: str) -> list[str]:
    out = [
        f"| {title} | Pairs | Related wrong | Edge type wrong | Parent pairs "
        "| Direction abstained | Direction wrong |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, g in groups.items():
        out.append(
            f"| {k} | {g['n']} | {g['related_wrong']} | {g['edge_wrong']} | {g['parent_pairs']} "
            f"| {g['direction_abstained']} | {g['direction_wrong']} |"
        )
    return out


def gallery_markdown(r: dict[str, Any]) -> str:
    t = r["totals"]
    lines = [
        "# Failure gallery",
        "",
        "Generated by `eval/phase5_errors.py` from `results/phase5_error_analysis.json`. "
        "Do not edit by hand.",
        "",
        f"Where the frozen model goes wrong on the {r['n_pairs']} test pairs "
        "(the single test run, D-049). "
        "Counts, not rates, because many groups are small. "
        "Evidence shows feature names and aggregate values only.",
        "",
        "## Totals",
        f"- Related or not, wrong: {t['related_wrong']} pairs.",
        f"- Edge type wrong: {t['edge_wrong']} pairs.",
        "- Direction wrong (decided, but the child was called the parent): "
        f"{t['direction_wrong']} parent pairs.",
        f"- Direction not decided: {t['direction_abstained']} parent pairs.",
        "",
        "## By pair kind",
        *_table(r["by_kind"], "Kind"),
        "",
        "## By mutation step from a to b",
        "A pair counts once for every step it used, so rows overlap.",
        "",
        *_table(r["by_step_to_b"], "Step"),
        "",
        "## By size of the smaller table",
        *_table(r["by_smaller_table_size"], "Rows"),
        "",
        "## Change labels missed on parent pairs",
        "| Label | Missed |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in r["labels_missed_on_parent_pairs"].items()],
        "",
        "## Most confident mistakes",
    ]
    for why, cases in r["most_confident_mistakes"].items():
        lines += ["", f"### {why[0].upper() + why[1:]}"]
        if not cases:
            lines.append("None.")
        for c in cases:
            lines += [
                "",
                f"**{c['pair_id']}** (base {c['base']}, kind {c['kind']}, "
                f"true edge {c['true_edge']}, steps to b: {', '.join(c['steps_to_b'])}; "
                f"true labels: {', '.join(c['true_labels']) or 'none'})",
                "",
                f"> {c['evidence']}",
            ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    provenance = stamp(load_settings().seed)
    result = run()
    if args.no_write:
        print(gallery_markdown(result))
        return
    print(write_result(RESULT_NAME, result, provenance=provenance))
    GALLERY.write_text(gallery_markdown(result), encoding="utf-8")
    print(GALLERY)


if __name__ == "__main__":
    main()
